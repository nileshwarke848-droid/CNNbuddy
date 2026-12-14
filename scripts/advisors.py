#!/usr/bin/env python3
"""A scripted panel of advisors that argues about a proposed feature.

Read this first: **this is not an AI.** There is no model, no network call and no
inference. It is a fixed set of rules written by a human, and every line it
prints is one of three things, labelled as such:

  measured  - a number this script computed just now, from this repository
  cited     - a fact with a file (and line) you can open and check
  reasoned  - an argument, which may be wrong; it is labelled so you can see it

A citation may carry an `expect` string: the exact words the cited line must still
contain. `--check-citations` fails if the file moved, the line drifted, or the
words changed, so this panel cannot quietly rot the way prose does.

The point of the panel is not to sound clever. It is to make a feature decision
reproducible: run it again next month and the numbers update themselves, and if
a citation drifts the script says so instead of quietly lying.

    python3 scripts/advisors.py                 # the default idea, full panel
    python3 scripts/advisors.py --list          # which ideas the panel knows
    python3 scripts/advisors.py --idea graph-engine
    python3 scripts/advisors.py --check-citations   # verify every file:line
    python3 scripts/advisors.py --json          # machine-readable

Adding an idea means adding evidence, not adding prose: see IDEAS at the bottom.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, "backend")
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

KINDS = ("measured", "cited", "reasoned")
VERDICTS = ("ADD NOW", "ADD SMALLER", "ADD LATER", "DON'T ADD")
# most conservative first — used to break ties
CONSERVATISM = ("DON'T ADD", "ADD LATER", "ADD SMALLER", "ADD NOW")


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Ev:
    """One reason. `source` is a repo-relative path, optionally `path:line`."""

    text: str
    source: str = ""
    kind: str = "reasoned"
    expect: str = ""   # substring the cited line must contain, so drift is caught

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown evidence kind {self.kind!r}")
        if self.expect and not self.source:
            raise ValueError("an expectation needs a file to check it against")


@dataclass
class Opinion:
    advisor: str
    role: str
    verdict: str
    headline: str
    evidence: List[Ev] = field(default_factory=list)
    conditions: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {self.verdict!r}")
        if not self.evidence:
            raise ValueError("an opinion with no reasons is just a mood")


@dataclass(frozen=True)
class Advisor:
    ident: str
    name: str
    role: str
    question: str


ADVISORS = (
    Advisor("teacher", "The Teacher", "beginner-first value",
            "Would someone who knows no AI jargon be better off, and could they understand it?"),
    Advisor("engineer", "The Engineer", "cost and blast radius",
            "How much of the codebase has to change, and what breaks if we get it wrong?"),
    Advisor("verifier", "The Verifier", "what can actually be proven",
            "What can we test here, what can we not, and what is already unverified?"),
    Advisor("seller", "The Honest Seller", "claims, licences and size",
            "What are we allowed to say about this, and what are we allowed to ship?"),
    Advisor("linguist", "The Linguist", "language reality",
            "Do the languages involved actually behave the way the idea assumes?"),
    Advisor("owner", "The Owner", "paid path and stage order",
            "Does this move the thing that has to be true before anyone pays?"),
)
ADVISOR_BY_ID = {a.ident: a for a in ADVISORS}


# ---------------------------------------------------------------------------
# Live measurements — every number the panel quotes comes from here
# ---------------------------------------------------------------------------

def _read(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
        return handle.read()


def _first_int(pattern: str, rel: str) -> int:
    match = re.search(pattern, _read(rel), re.M)
    if not match:
        raise SystemExit(f"advisors: pattern {pattern!r} not found in {rel} — the panel would be guessing")
    return int(match.group(1).replace("_", ""))


def _count(pattern: str, rel: str) -> int:
    return len(re.findall(pattern, _read(rel), re.M))


def _files_mentioning(patterns: Tuple[str, ...], roots: Tuple[str, ...]) -> List[str]:
    """Repo-relative files whose source mentions any of `patterns`."""
    hits: List[str] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, root)):
            dirnames[:] = [d for d in dirnames if d not in {"node_modules", "dist", "__pycache__", ".venv"}]
            for name in sorted(filenames):
                if not name.endswith((".py", ".ts", ".tsx")):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, name), ROOT)
                try:
                    text = _read(rel)
                except (OSError, UnicodeDecodeError):
                    continue
                if any(re.search(p, text) for p in patterns):
                    hits.append(rel)
    return sorted(hits)


def _load_module(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    if spec is None or spec.loader is None:
        raise SystemExit(f"advisors: cannot load {rel}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Sample sentences: one per language in the idea, plus mixed-script controls.
SAMPLES: Tuple[Tuple[str, str], ...] = (
    ("english", "the cat sat on the mat"),
    ("spanish", "El gato se sentó en la alfombra"),
    ("sanskrit", "धर्मो रक्षति रक्षितः"),
    ("sanskrit-2", "संस्कृतम् अध्येतुम् इच्छामि"),
)
NAMES: Tuple[str, ...] = ("sanskrit-words", "संस्कृत शब्द", "Español", "lemas-sánscrito")
# The pattern before the 2026-12-08 fix (kept so the panel can still show what
# it did), the verified fix, and — read live in measure() — the one in force.
WORD_REGEX_PRE_FIX = r"[\w]+"
WORD_REGEX_FIXED = r"[\w\u0300-\u036F\u0900-\u097F]+"
EMBEDDING_SHAPES: Tuple[Tuple[str, int, int], ...] = (
    ("a real English word vocabulary", 40_000, 64),
    ("a small word vocabulary", 10_000, 64),
    ("one vocabulary for all three scripts, character level", 200, 32),
    ("Devanagari letters and marks only", 120, 32),
)


@dataclass
class Measurements:
    param_cap: int
    cap_in_force: int
    ram_bytes: Optional[int]
    ram_words: Optional[str]
    max_categories: int
    soon_tools: int
    sequence_placeholders: List[str]
    layer_type_files: List[str]
    tests: int
    parity_cases: int
    torch_available: bool
    word_pattern: str
    tokeniser: Dict[str, Dict[str, object]]
    stopwords: int
    names: Dict[str, str]
    embeddings: List[Dict[str, object]]
    regex_comparison: Dict[str, Dict[str, int]]
    devanagari_digits: Optional[float]
    rupee_in_currency: bool


def measure() -> Measurements:
    from app.model_limits import max_parameters, memory_estimate, plain_bytes, total_ram_bytes
    param_cap = _first_int(r"^MAX_PARAMETERS_CEILING = ([\d_]+)", "backend/app/model_limits.py")
    cap_in_force = max_parameters()
    ram_bytes = total_ram_bytes()
    ram_words = plain_bytes(ram_bytes) if ram_bytes else None
    max_categories = _first_int(r"^MAX_CATEGORIES = (\d+)", "backend/app/tables.py")
    soon_tools = _count(r"kind: 'soon'", "frontend/src/lib/tools.ts")
    sequence_placeholders = sorted(
        re.findall(r"id: '(soon_[a-z]+)'", _read("frontend/src/lib/tools.ts"))
    )
    layer_type_files = _files_mentioning(
        (r"layer\.type", r"\bl\.type\b", r"['\"]conv2d['\"]"),
        ("backend/app", "frontend/src", "frontend/scripts"),
    )
    tests = sum(_count(r"^\s*def test_", os.path.relpath(os.path.join(dp, f), ROOT))
                for dp, _dn, fns in os.walk(os.path.join(ROOT, "backend", "tests"))
                for f in fns if f.endswith(".py"))
    try:
        parity = _load_module("scripts/check_simulators.py", "_advisors_parity")
        parity_cases = len(parity.CASES)
    except Exception:  # pragma: no cover - parity module is import-safe today
        parity_cases = -1
    try:
        import torch  # noqa: F401
        torch_available = True
    except Exception:
        torch_available = False

    from app.knowledge_pack import _STOP_WORDS, _WORDS, _tokens  # the app's only tokeniser
    word_pattern = _WORDS.pattern
    tokeniser: Dict[str, Dict[str, object]] = {}
    for label, sentence in SAMPLES:
        tokens = _tokens(sentence)
        tokeniser[label] = {
            "sentence": sentence,
            "real_words": len(sentence.split()),
            "tokens": len(tokens),
            "stopwords_dropped": sum(1 for t in tokens if t in _STOP_WORDS),
            "sample_tokens": tokens[:8],
        }

    from app.tables import TableError, safe_name, to_number
    names: Dict[str, str] = {}
    for name in NAMES:
        try:
            names[name] = f"accepted as {safe_name(name)!r}"
        except TableError as exc:
            names[name] = f"REFUSED — {exc}"

    embeddings = []
    for label, vocab, dims in EMBEDDING_SHAPES:
        params = vocab * dims
        cost = memory_estimate(params)
        embeddings.append({
            "label": label, "vocab": vocab, "dims": dims, "params": params,
            "share_of_cap": round(100.0 * params / cap_in_force, 4),
            "weights": cost["weights"], "training": cost["training"],
            "fits_here": None if ram_bytes is None else cost["trainingBytes"] <= ram_bytes,
        })

    regex_comparison: Dict[str, Dict[str, int]] = {}
    for label, sentence in SAMPLES:
        row: Dict[str, int] = {"real_words": len(sentence.split())}
        for key, pattern in (("current", word_pattern), ("fixed", WORD_REGEX_FIXED),
                             ("pre_fix", WORD_REGEX_PRE_FIX)):
            row[key] = len(re.findall(pattern, sentence, re.UNICODE))
        regex_comparison[label] = row

    return Measurements(
        param_cap=param_cap,
        cap_in_force=cap_in_force,
        ram_bytes=ram_bytes,
        ram_words=ram_words,
        max_categories=max_categories,
        soon_tools=soon_tools,
        sequence_placeholders=[s for s in sequence_placeholders if any(k in s for k in ("lstm", "gru", "transformer"))],
        layer_type_files=layer_type_files,
        tests=tests,
        parity_cases=parity_cases,
        torch_available=torch_available,
        word_pattern=word_pattern,
        tokeniser=tokeniser,
        stopwords=len(_STOP_WORDS),
        names=names,
        embeddings=embeddings,
        regex_comparison=regex_comparison,
        devanagari_digits=to_number("१२"),
        rupee_in_currency="₹" in _read("backend/app/tables.py"),
    )


# ---------------------------------------------------------------------------
# Idea 1 — language layers and lexicons (Sanskrit, English, Spanish)
# ---------------------------------------------------------------------------

def _text_teacher(m: Measurements) -> Opinion:
    t = m.tokeniser
    return Opinion(
        advisor="teacher", role=ADVISOR_BY_ID["teacher"].role, verdict="ADD LATER",
        headline="The job is real and recognisable; the framing is not. Call it “sort my text”.",
        evidence=[
            Ev("Text sorting is a job a beginner recognises — label my support messages, reviews or "
               "tickets by topic — and it is already on the agreed plan as stage 4.",
               "docs/PRODUCT_VISION.md", "cited", "**Text sorting**"),
            Ev(f"A spreadsheet model today throws a free-text column away with a plain sentence: a word "
               f"column may hold at most {m.max_categories} different values, and anything rarer is "
               f"reported as “that looks like free text, not a category”. So the app already meets text "
               f"and declines it politely.", "backend/app/tables.py:50", "cited", "MAX_CATEGORIES = 40"),
            Ev("Sequence models bring three concepts with no picture equivalent — tokenising, a "
               "vocabulary, and padding to a fixed length. Each one needs a Guide card, a family colour, "
               "a toolbox drawer and FAQ entries, in both content files, before a beginner can use it.",
               "frontend/src/lib/content.ts", "reasoned"),
            Ev(f"Measured: {len(m.sequence_placeholders)} of the "
               f"{m.soon_tools} “coming soon” toolbox entries are sequence blocks "
               f"({', '.join(m.sequence_placeholders)}). They create nothing today, which is the honest "
               f"state — but it means the drawers already promise this direction to users.",
               "frontend/src/lib/tools.ts:227", "cited", "soon_transformer"),
            Ev(f"Measured: the app's only tokeniser keeps the Sanskrit sentence "
               f"“{t['sanskrit']['sentence']}” — {t['sanskrit']['real_words']} real words — as "
               f"{t['sanskrit']['tokens']} whole tokens (it chopped them into fragments before "
               f"2026-12-08, now fixed and pinned by tests).",
               "backend/app/knowledge_pack.py:38", "measured", "_WORDS"),
        ],
        conditions=[
            "Name the feature for the job (“Sort my text”), never for the architecture.",
            "Keep the answer a category or a number, exactly like spreadsheet models, so one mental model covers both.",
            "Ship Guide cards and FAQ entries in both content files in the same commit as the feature.",
        ],
    )


def _text_engineer(m: Measurements) -> Opinion:
    return Opinion(
        advisor="engineer", role=ADVISOR_BY_ID["engineer"].role, verdict="ADD SMALLER",
        headline="Sequences do not need the graph engine, but they do need a third shape idea — unless you go character level.",
        evidence=[
            Ev(f"Measured: {len(m.layer_type_files)} files in the repo switch on a block type. Every new "
               f"block type is a change across all of them (simulators, model builder, exporters, "
               f"parameter estimate, shared-training bounds, Grad-CAM, canvas, palette, properties, "
               f"docs and the offline export check).", "", "measured"),
            Ev(f"Measured: CI compares the Python and TypeScript simulators on {m.parity_cases} cases. "
               f"Both track (channels, spatial) plus a `flat` flag — a sequence adds a time axis that "
               f"both must learn, and the parity battery must grow with it.",
               "scripts/check_simulators.py:31", "cited", "CASES = ["),
            Ev(f"Measured: PyTorch is {'available' if m.torch_available else 'NOT available'} in this "
               f"sandbox, so nn.Embedding and nn.LSTM "
               f"{'could be executed' if m.torch_available else 'cannot be executed here — only their arithmetic can be tested'}.",
               "", "measured"),
            Ev("The canvas is an ordered chain and lines a user drags between blocks are ignored, so a "
               "text model would inherit that limitation, not add to it — sequences are still one "
               "straight chain of blocks.", "docs/ROADMAP_2_AUDIT.md", "cited"),
            Ev("The smallest honest version needs no new shape concept at all: count characters (or "
               "character n-grams) into a fixed-width vector and feed the existing dense path. That "
               "reuses the spreadsheet planner, its caps and its refusals.",
               "backend/app/model_limits.py", "reasoned", "PICTURE_ONLY_LAYERS = ("),
        ],
        conditions=[
            "Character level first; no new shape dimension until the current 14 blocks have had a real PyTorch run.",
            "Any new block type lands with simulator cases in both languages and a parity entry in the same commit.",
            "Reuse the spreadsheet planner's caps and refusal sentences rather than inventing a second set.",
        ],
    )


def _text_verifier(m: Measurements) -> Opinion:
    return Opinion(
        advisor="verifier", role=ADVISOR_BY_ID["verifier"].role, verdict="DON'T ADD",
        headline="Not yet: the last batch of blocks has never run, and a new modality multiplies the unverified surface.",
        evidence=[
            Ev("Nothing in the newest batch has executed on a real PyTorch machine — table training, "
               "table labelling, picture prediction, Grad-CAM, ONNX export and all fourteen new blocks "
               "are unit-tested only. That is written down as the honest state.",
               "docs/WHATS_MISSING.md", "cited", "Phase 2 (in progress)"),
            Ev(f"Measured: PyTorch is {'available' if m.torch_available else 'not installed here'}; the "
               f"backend suite has {m.tests} test functions (pytest collects two more through "
               f"parametrisation). The only text any of them touch is word columns turned into "
               f"categories and Knowledge Pack keywords — nothing feeds text to a model as a "
               f"sequence.", "", "measured"),
            Ev("The whole manual list a sandbox cannot prove is one page, and stage 0 of it is “build and "
               "run the installer on a real PC”. Adding a modality before that page is cleared means the "
               "page grows faster than the verification does.",
               "docs/MANUAL_TEST_CHECKLIST.md", "cited"),
            Ev("The repo's rule is that unverified work is labelled, not hidden — so a text feature "
               "would ship with the same “not run on a real machine yet” label the spreadsheet models "
               "carry, and two unverified modalities are harder to trust than one.",
               "CONTRIBUTING.md", "cited", "Honesty over impressiveness"),
        ],
        conditions=[
            "Clear the manual checklist on a real machine first — that is the gate, not a nicety.",
            "Whatever ships must be testable without torch (tokeniser, vocabulary, padding, planner) plus one named manual step.",
            "Do not start a second unverified modality while the first is still unverified.",
        ],
    )


def _text_seller(m: Measurements) -> Opinion:
    big = dict(m.embeddings[0])
    small = m.embeddings[2]
    big["share_of_cap_old"] = round(100.0 * big["params"] / 5_000_000, 1)
    return Opinion(
        advisor="seller", role=ADVISOR_BY_ID["seller"].role, verdict="ADD SMALLER",
        headline="“LLM layers” is a claim this app is not allowed to make; a character-level text sorter is.",
        evidence=[
            Ev("The honest list already rules the framing out: “Not on the roadmap, ever: an AI of any "
               "size”. A model this app can build is not an LLM and must never be described as one, in "
               "the UI or the docs.", "docs/WHATS_MISSING.md", "cited", "Not on the roadmap, ever"),
            Ev(f"Retired argument, recorded so nobody revives it: this panel used to object that a word "
               f"vocabulary would eat {big['share_of_cap_old']}% of a five-million-parameter cap. On "
               f"2026-12-04 the owner raised the ceiling to {m.param_cap:,} and replaced the fixed cap "
               f"with a memory check, so size is no longer the objection — {big['label']} "
               f"({big['vocab']:,} × {big['dims']}) is {big['params']:,} parameters, {big['weights']} of "
               f"weights and {big['training']} while training, which "
               f"{'fits' if big['fits_here'] else 'does not fit'} in the {m.ram_words or 'unreadable'} "
               f"this computer has.", "backend/app/model_limits.py", "measured", "MAX_PARAMETERS_CEILING"),
            Ev(f"What replaces it is data, not parameters: an embedding trained from scratch on a few "
               f"thousand sentences on a CPU learns weak word meanings, and no licence-clean lexicon or "
               f"pre-trained vector can ship inside an offline MIT app. {small['label']} "
               f"({small['vocab']} × {small['dims']}, {small['weights']} of weights) is the honest size "
               f"for what this app can actually teach.", "", "reasoned"),
            Ev("Bundling lexicons collides with two standing promises: the app runs offline (nothing is "
               "downloaded at run time) and the repo is MIT (anything bundled must permit "
               "redistribution). Pre-trained word vectors are hundreds of megabytes, which also breaks "
               "the “runs on an ordinary laptop” claim.", "README.md", "cited", "## License"),
            Ev("“Sanskrit, English, Spanish only, for now” is a support commitment, not a data file: each "
               "language adds stopword lists, sample data, Guide text and test fixtures, in two content "
               "files that CI keeps in step.", "backend/app/content.py", "reasoned"),
            Ev("Whatever ships must publish its own limits the way spreadsheet models do — vocabulary "
               "size, memory cost, and the sentence “a pattern in your data is correlation, not "
               "cause”.", "docs/WHATS_MISSING.md", "cited", "correlation, not cause"),
        ],
        conditions=[
            "Never use LLM, transformer, GPT or “understands language” in the UI, docs or website for this feature.",
            "Publish the vocabulary size and the memory cost next to the model summary.",
            "No bundled lexicon until its licence is checked and recorded in the repo; a word list is data with an owner.",
            "Say plainly what it cannot do: no translation, no grammar, no meaning.",
        ],
    )


def _text_linguist(m: Measurements) -> Opinion:
    t = m.tokeniser
    rc = m.regex_comparison
    return Opinion(
        advisor="linguist", role=ADVISOR_BY_ID["linguist"].role, verdict="ADD SMALLER",
        headline="Three real language bugs — all fixed on 2026-12-08; keep the tests that pin them.",
        evidence=[
            Ev(f"Measured: the shipped tokeniser uses `{m.word_pattern}` and keeps Devanagari whole — "
               f"“{t['sanskrit']['sentence']}” ({t['sanskrit']['real_words']} real words) becomes "
               f"{t['sanskrit']['tokens']} tokens, not the {rc['sanskrit']['pre_fix']} fragments the old "
               f"`\\w` pattern produced before 2026-12-08. Recorded so nobody reverts the fix.",
               "backend/app/knowledge_pack.py:38", "measured", "_WORDS"),
            Ev(f"Measured: the shipped pattern equals the verified fix `{WORD_REGEX_FIXED}` — English "
               f"({rc['english']['current']} → {rc['english']['fixed']}), Spanish "
               f"({rc['spanish']['current']} → {rc['spanish']['fixed']}) and digit tokens are unchanged, "
               f"and both Sanskrit samples match their real word counts.",
               "backend/app/knowledge_pack.py:38", "measured", "_WORDS"),
            Ev(f"Measured: the stopword list holds {m.stopwords} hand-picked function words across "
               f"English, Spanish and Hindi/Sanskrit (sources recorded in the file) — the English "
               f"sentence now loses {t['english']['stopwords_dropped']} filler tokens and the Spanish "
               f"one {t['spanish']['stopwords_dropped']}, where before 2026-12-08 only English was "
               f"filtered and ranking was silently English-biased.",
               "backend/app/knowledge_pack.py:39", "measured", "_STOP_WORDS"),
            Ev("Measured: naming keeps any script — " + "; ".join(f"{n} {r}" for n, r in m.names.items()) +
               ". ONNX export accepts Unicode custom dataset names too (ASCII-only until 2026-12-08).",
               "backend/app/tables.py:69", "measured", "def safe_name"),
            Ev(f"Measured, now consistent: the number parser reads Devanagari digits "
               f"(“१२” → {m.devanagari_digits}) and the currency set "
               f"{'includes' if m.rupee_in_currency else 'omits'} the rupee — the app accepts Sanskrit "
               f"numerals and, since 2026-12-08, Sanskrit names as well.",
               "backend/app/tables.py:57", "measured", "_CURRENCY"),
            Ev("Sanskrit is not a word-list problem. It is heavily inflectional — one root yields many "
               "surface forms — and it uses sandhi, where neighbouring words merge, so whitespace "
               "tokenising is wrong in a way it is not for English or Spanish. A lexicon that actually "
               "works is a morphological analyser, which is a research project rather than a data file.",
               "", "reasoned"),
            Ev("A character-level vocabulary sidesteps all three languages at once: Devanagari letters "
               "and marks, Latin letters with accents, and digits fit in a couple of hundred symbols, "
               "and there is no out-of-vocabulary word to explain.", "", "reasoned"),
        ],
        conditions=[
            "The tokeniser, name-slug and stopword fixes of 2026-12-08 are pinned by tests — do not weaken them.",
            "Stopword lists stay hand-picked function words with their source recorded in the file; no third-party list without a licence check.",
            "Use one character-level vocabulary covering all three scripts instead of three word lists.",
            "Never claim translation, grammar checking, or meaning.",
        ],
    )


def _text_owner(m: Measurements) -> Opinion:
    return Opinion(
        advisor="owner", role=ADVISOR_BY_ID["owner"].role, verdict="ADD LATER",
        headline="It is already stage 4 of the paid path. Stages 2c and 3 come first, and they are the owner's work.",
        evidence=[
            Ev("The agreed delivery order is: 2c — printable one-page report and spreadsheet code export "
               "(next); 3 — licence keys, pricing page, signing certificate, automatic updates; 4 — text "
               "sorting and classroom packs.", "docs/PRODUCT_VISION.md", "cited", "| 2c | One-page printable report"),
            Ev("The gate before any revenue is a real Windows install, code signing, licence clarity and "
               "the owner's own business setup. A new modality does not move that gate.",
               "docs/PRODUCT_VISION.md", "cited", "| 3 | Licence keys"),
            Ev("“Sort my text into topics” is a sellable classroom and small-business job. “LLM layers” "
               "is not sellable by an app that is not allowed to claim an LLM.", "", "reasoned"),
            Ev(f"Measured: PyTorch is {'available' if m.torch_available else 'unavailable'} here and the "
               f"newest blocks have not run on a real machine, so the binding constraint on this project "
               f"is the owner's hardware time, not the number of features.",
               "docs/MANUAL_TEST_CHECKLIST.md", "measured"),
        ],
        conditions=[
            "Keep the stage order; text sorting stays stage 4 unless 2c and 3 are done.",
            "If it ships early, ship the smallest slice — sort a text column into categories — behind the same honesty labels as spreadsheet models.",
        ],
    )


# ---------------------------------------------------------------------------
# Idea 2 — the graph engine (kept short, to prove the panel is reusable)
# ---------------------------------------------------------------------------

def _graph_teacher(m: Measurements) -> Opinion:
    return Opinion(
        advisor="teacher", role=ADVISOR_BY_ID["teacher"].role, verdict="ADD LATER",
        headline="Branching is what makes Inception and U-Net possible, but a beginner does not need it in week one.",
        evidence=[
            Ev("Every starter recipe the app teaches is a straight chain, and the six-step Guide assumes "
               "one path from Start to Decide.", "docs/START_HERE.md", "cited", "Your first model"),
            Ev("The blocks that already contain a join — Residual Block, Bottleneck, Inverted Residual, "
               "SE Block — give beginners the benefit of branching without the complexity of drawing it.",
               "backend/app/model.py:49", "cited", "class ResidualBlock"),
        ],
        conditions=["Keep the chain as the default view; make branching an explicit step, not a new assumption."],
    )


def _graph_engineer(m: Measurements) -> Opinion:
    return Opinion(
        advisor="engineer", role=ADVISOR_BY_ID["engineer"].role, verdict="ADD LATER",
        headline="Its own branch and its own release. Not a canvas tweak, and not alongside anything else.",
        evidence=[
            Ev(f"Measured: {len(m.layer_type_files)} files switch on block type, and a graph model "
               f"changes the data shape underneath all of them — each block stores its inputs instead of "
               f"relying on list order.", "", "measured"),
            Ev(f"Measured: the parity battery has {m.parity_cases} cases comparing two independent "
               f"simulators; a graph rewrite has to rewrite both and grow the battery before it can be "
               f"trusted.", "scripts/check_simulators.py:31", "cited", "CASES = ["),
            Ev("Saved projects live in browser storage as an ordered list, so a graph model needs a "
               "migration for every project a user already has.", "frontend/src/App.tsx", "cited"),
            Ev(f"Measured: PyTorch is {'available' if m.torch_available else 'not available'} here, so a "
               f"rewritten model builder cannot be executed in this sandbox — the riskiest part of the "
               f"change is the part least testable here.", "", "measured"),
        ],
        conditions=[
            "Land it atomically: the chain keeps working until parity, CI and the manual checklist all pass on the graph model.",
            "Migrate saved projects, and refuse loudly rather than silently reinterpreting an old project.",
        ],
    )


def _graph_verifier(m: Measurements) -> Opinion:
    return Opinion(
        advisor="verifier", role=ADVISOR_BY_ID["verifier"].role, verdict="ADD LATER",
        headline="Testable in principle — but only after the current batch has been run once on real hardware.",
        evidence=[
            Ev("Shape arithmetic, cycle detection and exporter output are all testable without torch, "
               "which is how the current suite works.", "backend/tests/test_shape_blocks.py", "cited"),
            Ev("The unrun list is already long; adding a rewrite to it would make the honest label cover "
               "most of the app.", "docs/WHATS_MISSING.md", "cited", "Phase 2 (in progress)"),
        ],
        conditions=["Clear the manual checklist first.", "Add graph cases to the parity battery in the same commit."],
    )


def _graph_seller(m: Measurements) -> Opinion:
    return Opinion(
        advisor="seller", role=ADVISOR_BY_ID["seller"].role, verdict="ADD SMALLER",
        headline="Fix the smaller lie first: the connectable dots that do nothing.",
        evidence=[
            Ev("Today a user can drag a line between two blocks and the app ignores it — training, both "
               "exporters, both simulators and the model check all follow the list order. That is a "
               "defect, not a missing feature, and it is cheaper than the graph.",
               "docs/ROADMAP_2_AUDIT.md", "cited"),
            Ev("Inception, U-Net and transformers are already listed as needing a graph rather than a "
               "chain, so the docs do not overclaim today.", "docs/WHAT_IT_CAN_DO.md", "cited", "needs a *graph* rather than a chain"),
        ],
        conditions=[
            "Either make a drag mean “move this block here”, or remove the connectable affordance — before promising branching.",
        ],
    )


def _graph_owner(m: Measurements) -> Opinion:
    return Opinion(
        advisor="owner", role=ADVISOR_BY_ID["owner"].role, verdict="ADD LATER",
        headline="It unlocks the ambitious models, but it does not unlock revenue.",
        evidence=[
            Ev("The paid path is table models (built), the printable report, saved recipes, text sorting "
               "and classroom packs — none of which need a graph.", "docs/PRODUCT_VISION.md", "cited", "Real table/spreadsheet models"),
            Ev("Stage 3 (signing, licence, updates) is the gate, and it is owner work on real hardware.",
               "docs/PRODUCT_VISION.md", "cited", "| 3 | Licence keys"),
        ],
        conditions=["Schedule it after stage 2c and after the real-machine run, as its own release."],
    )


# ---------------------------------------------------------------------------
# Ideas and the chair
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Idea:
    ident: str
    title: str
    ask: str
    as_described: str
    smaller: str
    panel: Dict[str, Callable[[Measurements], Opinion]]


IDEAS: Tuple[Idea, ...] = (
    Idea(
        ident="text-and-lexicons",
        title="Language layers and lexicons (Sanskrit, English, Spanish)",
        ask=("Add the layers LLMs use — embedding and sequence blocks — plus lexicons for Sanskrit, "
             "English and Spanish, so CNNbuddy can work with language."),
        as_described="LLM-style language layers plus three bundled lexicons",
        smaller=("a character-level “sort my text” model — one small vocabulary covering all three "
                 "scripts, a category or a number answer, reusing the spreadsheet planner — with the "
                 "three language bugs fixed first"),
        panel={
            "teacher": _text_teacher,
            "engineer": _text_engineer,
            "verifier": _text_verifier,
            "seller": _text_seller,
            "linguist": _text_linguist,
            "owner": _text_owner,
        },
    ),
    Idea(
        ident="graph-engine",
        title="A real graph canvas (branching, merging, joins)",
        ask=("Replace the ordered chain with a graph so blocks can have several inputs, and so Add, "
             "Concatenate, Split and Merge exist as blocks."),
        as_described="a full graph canvas with join blocks",
        smaller="make the connectable dots honest — a drag means “move this block here”",
        panel={
            "teacher": _graph_teacher,
            "engineer": _graph_engineer,
            "verifier": _graph_verifier,
            "seller": _graph_seller,
            "owner": _graph_owner,
        },
    ),
)
IDEA_BY_ID = {i.ident: i for i in IDEAS}


def convene(idea: Idea, m: Measurements) -> List[Opinion]:
    """Run the panel. Deterministic: advisor order is fixed, nothing is sampled."""
    return [idea.panel[ident](m) for ident in ADVISOR_BY_ID if ident in idea.panel]


@dataclass
class Decision:
    idea: str
    opinions: List[Opinion]
    tally: Dict[str, int]
    as_described: str
    smaller: str
    recommendation: str
    conditions: List[str]


def decide(idea: Idea, opinions: List[Opinion]) -> Decision:
    tally: Dict[str, int] = {v: 0 for v in VERDICTS}
    for op in opinions:
        tally[op.verdict] += 1
    blockers = [op for op in opinions if op.verdict == "DON'T ADD"]
    approvals = [op for op in opinions if op.verdict in ("ADD NOW", "ADD SMALLER", "ADD LATER")]

    as_described = "APPROVED" if (not blockers and tally["ADD NOW"] >= max(2, len(opinions) - 1)) else "NOT APPROVED"
    smaller = "APPROVED WITH CONDITIONS" if (len(approvals) * 2 >= len(opinions) and approvals) else "NOT APPROVED"

    # most conservative verdict that at least half the panel supports
    modal = CONSERVATISM[0]
    for verdict in CONSERVATISM:
        if tally[verdict] * 2 >= len(opinions):
            modal = verdict
            break

    conditions: List[str] = []
    for op in opinions:
        for condition in op.conditions:
            if condition not in conditions:
                conditions.append(condition)

    if as_described == "APPROVED":
        recommendation = f"Build it as described. Panel verdict: {modal}."
    elif smaller == "APPROVED WITH CONDITIONS":
        recommendation = (
            f"Do not build it as described ({idea.as_described}) — {as_described.lower()}, "
            f"{len(blockers)} advisor{'' if len(blockers) == 1 else 's'} against and nobody voted ADD NOW. "
            f"Build the smaller version instead: {idea.smaller}. Panel verdict: {modal}, "
            f"{len(conditions)} conditions below."
        )
    else:
        recommendation = f"Do not build this now, in any size. Panel verdict: {modal}."

    return Decision(
        idea=idea.ident, opinions=opinions, tally=tally, as_described=as_described,
        smaller=smaller, recommendation=recommendation, conditions=conditions,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def render(idea: Idea, m: Measurements, decision: Decision) -> str:
    out: List[str] = []
    bar = "=" * 78
    out.append(bar)
    out.append(f"SCRIPTED ADVISOR PANEL — {idea.title}")
    out.append(bar)
    out.append("This panel is a script, not an AI. Every line is labelled measured, cited or reasoned.")
    out.append("Citations are resolved against the files as they are right now.")
    out.append("")
    out.append(f"The idea: {idea.ask}")
    out.append("")
    out.append("Numbers it used, measured from this repository just now:")
    out.append(f"  parameter ceiling        {m.param_cap:,} (in force: {m.cap_in_force:,})")
    out.append(f"  memory rule              refuses only when it cannot fit; this computer has {m.ram_words or 'unreadable'}")
    out.append(f"  word-column categories   {m.max_categories} distinct values max")
    out.append(f"  files switching on type  {len(m.layer_type_files)}")
    out.append(f"  simulator parity cases   {m.parity_cases}")
    out.append(f"  backend test functions   {m.tests}")
    out.append(f"  PyTorch in this sandbox  {'yes' if m.torch_available else 'no'}")
    out.append(f"  stopword list            {m.stopwords} words (English, Spanish, Hindi/Sanskrit)")
    out.append("")
    for op in decision.opinions:
        advisor = ADVISOR_BY_ID[op.advisor]
        out.append("-" * 78)
        out.append(f"{advisor.name} — {advisor.role}")
        out.append(f"Question: {advisor.question}")
        out.append(f"VERDICT: {op.verdict}")
        out.append(f"Position: {op.headline}")
        for ev in op.evidence:
            source = f"  [{ev.kind}" + (f": {ev.source}" if ev.source else "") + "]"
            out.append(f"  • {ev.text}{source}")
        if op.conditions:
            out.append("  Requires:")
            for condition in op.conditions:
                out.append(f"    - {condition}")
        out.append("")
    out.append(bar)
    out.append("THE CHAIR")
    out.append(bar)
    out.append("Votes: " + " · ".join(f"{v} {n}" for v, n in decision.tally.items() if n))
    out.append("")
    out.append(f"As described ({idea.as_described}): {decision.as_described}")
    out.append(f"Smaller version: {decision.smaller}")
    out.append("")
    out.append(decision.recommendation)
    out.append("")
    out.append("Conditions (all of them, in advisor order):")
    for index, condition in enumerate(decision.conditions, start=1):
        out.append(f"  {index:2d}. {condition}")
    out.append("")
    out.append("Reproduce with: python3 scripts/advisors.py --idea " + idea.ident)
    out.append("Check every citation with: python3 scripts/advisors.py --check-citations")
    return "\n".join(out)


_LINE_CACHE: Dict[str, List[str]] = {}


def _lines(rel: str) -> List[str]:
    if rel not in _LINE_CACHE:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
            _LINE_CACHE[rel] = handle.read().split("\n")
    return _LINE_CACHE[rel]


def resolve_source(source: str, expect: str) -> Tuple[str, Optional[str]]:
    """Return (current `path:line`, problem or None).

    With a line number, that line must still contain `expect` — code citations are
    exact, and drift is an error a human should see. Without one, the line holding
    `expect` is found now, so prose documents can be edited without breaking the
    panel; if the words are gone, that is still an error.
    """
    rel, _, line = source.partition(":")
    if not os.path.exists(os.path.join(ROOT, rel)):
        return source, f"missing file {rel}"
    lines = _lines(rel)
    if line:
        try:
            number = int(line)
        except ValueError:
            return source, f"bad line number in {source}"
        if not 1 <= number <= len(lines):
            return source, f"{source} is past the end of the file ({len(lines)} lines)"
        if expect and expect not in lines[number - 1]:
            return source, (f"{source} no longer says {expect!r} — it says "
                            f"{lines[number - 1].strip()[:70]!r}")
        return f"{rel}:{number}", None
    if not expect:
        return rel, None
    hits = [i + 1 for i, text in enumerate(lines) if expect in text]
    if not hits:
        return source, f"{rel} no longer contains {expect!r} anywhere"
    return f"{rel}:{hits[0]}", None


def citation_problems(opinions: List[Opinion]) -> List[str]:
    """Every citation must resolve inside this repo and still say what is claimed."""
    problems: List[str] = []
    for op in opinions:
        for ev in op.evidence:
            if not ev.source:
                continue
            _resolved, problem = resolve_source(ev.source, ev.expect)
            if problem:
                problems.append(f"{op.advisor}: {problem}")
            rel = ev.source.partition(":")[0]
            if ev.kind == "cited" and not rel.startswith(
                    ("docs/", "backend/", "frontend/", "scripts/", "CONTRIBUTING", "README")):
                problems.append(f"{op.advisor}: citation {rel} does not look like a repo path")
    return problems


def with_resolved_citations(opinions: List[Opinion]) -> List[Opinion]:
    """Same opinions, with every citation pointing at the line that is true today."""
    out: List[Opinion] = []
    for op in opinions:
        evidence = []
        for ev in op.evidence:
            if ev.source:
                resolved, problem = resolve_source(ev.source, ev.expect)
                if problem is None:
                    ev = Ev(ev.text, resolved, ev.kind, ev.expect)
            evidence.append(ev)
        out.append(Opinion(op.advisor, op.role, op.verdict, op.headline, evidence, list(op.conditions)))
    return out


def to_json(idea: Idea, m: Measurements, decision: Decision) -> str:
    return json.dumps({
        "idea": {"id": idea.ident, "title": idea.title, "ask": idea.ask},
        "measurements": {
            "param_cap": m.param_cap, "max_categories": m.max_categories,
            "soon_tools": m.soon_tools, "sequence_placeholders": m.sequence_placeholders,
            "layer_type_files": len(m.layer_type_files), "tests": m.tests,
            "parity_cases": m.parity_cases, "torch_available": m.torch_available,
            "stopwords": m.stopwords, "tokeniser": m.tokeniser, "names": m.names,
            "embeddings": m.embeddings, "regex_comparison": m.regex_comparison,
            "devanagari_digits": m.devanagari_digits,
        },
        "opinions": [{
            "advisor": op.advisor, "verdict": op.verdict, "headline": op.headline,
            "evidence": [{"text": e.text, "source": e.source, "kind": e.kind} for e in op.evidence],
            "conditions": op.conditions,
        } for op in decision.opinions],
        "tally": decision.tally,
        "as_described": decision.as_described,
        "smaller": decision.smaller,
        "recommendation": decision.recommendation,
        "conditions": decision.conditions,
    }, indent=2, ensure_ascii=False)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--idea", default=IDEAS[0].ident, help="idea id (see --list)")
    parser.add_argument("--list", action="store_true", help="list the ideas the panel knows")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--check-citations", action="store_true",
                        help="verify every file:line citation resolves, then exit")
    args = parser.parse_args(argv)

    if args.list:
        for idea in IDEAS:
            print(f"{idea.ident:22s} {idea.title} ({len(idea.panel)} advisors)")
        return 0

    if args.idea not in IDEA_BY_ID:
        print(f"unknown idea {args.idea!r}. Known: {', '.join(IDEA_BY_ID)}", file=sys.stderr)
        return 2

    idea = IDEA_BY_ID[args.idea]
    m = measure()
    opinions = convene(idea, m)

    if args.check_citations:
        all_opinions: List[Opinion] = []
        for every in IDEAS:
            all_opinions.extend(convene(every, m))
        problems = citation_problems(all_opinions)
        for problem in problems:
            print("FAIL", problem)
        if problems:
            print(f"\n{len(problems)} citation(s) do not resolve — fix the panel before trusting it.")
            return 1
        print(f"all citations resolve across {len(IDEAS)} ideas and {len(all_opinions)} opinions")
        return 0

    opinions = with_resolved_citations(opinions)
    decision = decide(idea, opinions)
    print(to_json(idea, m, decision) if args.json else render(idea, m, decision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
