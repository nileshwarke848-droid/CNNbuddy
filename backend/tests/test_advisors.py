"""Tests for the scripted advisor panel (`scripts/advisors.py`).

The panel's whole value is that it cannot quietly rot: every number it prints is
measured from this repository at run time, and every citation carries the exact
words the cited line must still contain. These tests hold it to that, so CI fails
when a claim drifts instead of when a user notices.
"""
import importlib.util
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PANEL_PATH = os.path.join(ROOT, "scripts", "advisors.py")


@pytest.fixture(scope="module")
def panel():
    spec = importlib.util.spec_from_file_location("advisors_panel", PANEL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules, so the module
    # has to be registered before it is executed, not after.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


@pytest.fixture(scope="module")
def measurements(panel):
    return panel.measure()


@pytest.fixture(scope="module")
def every_opinion(panel, measurements):
    opinions = []
    for idea in panel.IDEAS:
        opinions.extend(panel.convene(idea, measurements))
    return opinions


# ---------------------------------------------------------------------------
# The panel must stay honest about what it is
# ---------------------------------------------------------------------------

def test_the_panel_says_it_is_not_an_ai(panel, measurements):
    source = open(PANEL_PATH, encoding="utf-8").read()
    assert "this is not an ai" in source.lower()
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    decision = panel.decide(idea, panel.convene(idea, measurements))
    rendered = panel.render(idea, measurements, decision)
    assert "not an AI" in rendered
    assert "measured, cited or reasoned" in rendered


def test_every_reason_is_labelled(panel, every_opinion):
    for opinion in every_opinion:
        for ev in opinion.evidence:
            assert ev.kind in panel.KINDS
            if ev.expect:
                assert ev.source, "an expectation needs a file to check it against"


def test_an_opinion_needs_at_least_one_reason(panel):
    with pytest.raises(ValueError):
        panel.Opinion(advisor="teacher", role="x", verdict="ADD NOW", headline="y", evidence=[])


def test_unknown_verdict_and_kind_are_rejected(panel):
    with pytest.raises(ValueError):
        panel.Opinion(advisor="teacher", role="x", verdict="MAYBE", headline="y",
                      evidence=[panel.Ev("because")])
    with pytest.raises(ValueError):
        panel.Ev("because", kind="vibes")


# ---------------------------------------------------------------------------
# Citations must resolve, and must still say what the panel claims they say
# ---------------------------------------------------------------------------

def test_every_citation_resolves_and_matches(panel, every_opinion):
    problems = panel.citation_problems(every_opinion)
    assert problems == [], "\n".join(problems)


def test_citation_check_catches_a_moved_line(panel):
    broken = panel.Opinion(
        advisor="teacher", role="x", verdict="ADD NOW", headline="y",
        evidence=[panel.Ev("a claim", "backend/app/tables.py:50", "cited", "THIS TEXT IS NOT THERE")],
    )
    problems = panel.citation_problems([broken])
    assert len(problems) == 1 and "no longer says" in problems[0]


def test_prose_citations_resolve_to_a_line_that_is_true_today(panel):
    source, problem = panel.resolve_source("docs/WHATS_MISSING.md", "Not on the roadmap, ever")
    assert problem is None
    assert re.fullmatch(r"docs/WHATS_MISSING\.md:\d+", source), source
    rel, _, line = source.partition(":")
    text = open(os.path.join(ROOT, rel), encoding="utf-8").read().split("\n")[int(line) - 1]
    assert "Not on the roadmap, ever" in text


def test_a_citation_whose_words_are_gone_fails(panel):
    source, problem = panel.resolve_source("docs/WHATS_MISSING.md", "a sentence nobody ever wrote")
    assert problem is not None and "no longer contains" in problem


def test_code_citations_stay_exact(panel):
    source, problem = panel.resolve_source("backend/app/tables.py:50", "MAX_CATEGORIES = 40")
    assert problem is None and source == "backend/app/tables.py:50"


def test_rendered_output_carries_resolved_line_numbers(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    opinions = panel.with_resolved_citations(panel.convene(idea, measurements))
    rendered = panel.render(idea, measurements, panel.decide(idea, opinions))
    assert "docs/WHATS_MISSING.md:" in rendered
    assert "Citations are resolved against the files as they are right now" in rendered


def test_citation_check_catches_a_missing_file(panel):
    broken = panel.Opinion(
        advisor="teacher", role="x", verdict="ADD NOW", headline="y",
        evidence=[panel.Ev("a claim", "docs/PLAN.md", "cited")],
    )
    problems = panel.citation_problems([broken])
    assert len(problems) == 1 and "missing file" in problems[0]


def test_citation_check_catches_a_line_past_the_end(panel):
    broken = panel.Opinion(
        advisor="teacher", role="x", verdict="ADD NOW", headline="y",
        evidence=[panel.Ev("a claim", "README.md:999999", "cited")],
    )
    problems = panel.citation_problems([broken])
    assert len(problems) == 1 and "past the end" in problems[0]


# ---------------------------------------------------------------------------
# Measurements must be real, and must agree with the rest of the repo
# ---------------------------------------------------------------------------

def test_measured_numbers_are_sane(panel, measurements):
    assert measurements.param_cap == 10_000_000_000, "the owner set this ceiling on 2026-12-04"
    assert measurements.cap_in_force == measurements.param_cap
    assert measurements.ram_bytes is None or measurements.ram_bytes > 0
    assert measurements.max_categories == 40
    assert measurements.tests > 200, "the suite is bigger than this; the counter broke"
    assert measurements.parity_cases > 0
    assert len(measurements.layer_type_files) > 10
    assert measurements.stopwords > 0
    assert measurements.soon_tools > 0


def test_test_counter_matches_the_files_on_disk(panel, measurements):
    counted = 0
    for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, "backend", "tests")):
        for name in filenames:
            if name.endswith(".py"):
                with open(os.path.join(dirpath, name), encoding="utf-8") as handle:
                    counted += len(re.findall(r"^\s*def test_", handle.read(), re.M))
    assert counted == measurements.tests


def test_layer_type_file_list_is_real(panel, measurements):
    for rel in measurements.layer_type_files:
        assert os.path.exists(os.path.join(ROOT, rel)), rel


def test_sequence_blocks_are_still_placeholders(panel, measurements):
    """The panel claims LSTM/GRU/Transformer create nothing; keep that true."""
    source = open(os.path.join(ROOT, "frontend", "src", "lib", "tools.ts"), encoding="utf-8").read()
    for ident in measurements.sequence_placeholders:
        line = next(l for l in source.split("\n") if f"id: '{ident}'" in l)
        assert "kind: 'soon'" in line, f"{ident} is no longer a placeholder — update the panel"
    assert {"soon_lstm", "soon_gru", "soon_transformer"} <= set(measurements.sequence_placeholders)


# ---------------------------------------------------------------------------
# The language findings are the point of the panel — pin them down
# ---------------------------------------------------------------------------

def test_devanagari_tokeniser_keeps_words_whole(panel, measurements):
    """Fixed 2026-12-08: the shipped tokeniser must match real word counts."""
    sanskrit = measurements.tokeniser["sanskrit"]
    assert sanskrit["tokens"] == sanskrit["real_words"], (
        "the Knowledge Pack tokeniser fix regressed — update the panel's Linguist evidence")
    assert measurements.tokeniser["sanskrit-2"]["tokens"] == \
        measurements.tokeniser["sanskrit-2"]["real_words"]
    assert measurements.tokeniser["english"]["tokens"] == measurements.tokeniser["english"]["real_words"]


def test_the_shipped_regex_is_the_verified_fix(panel, measurements):
    """The live pattern must equal the verified fix, with pre-fix kept on record."""
    for label, row in measurements.regex_comparison.items():
        assert row["current"] == row["fixed"] == row["real_words"], label
        if label.startswith("sanskrit"):
            assert row["pre_fix"] > row["real_words"], (
                f"keep the pre-fix chopping record for {label}")


def test_non_ascii_names_are_accepted_as_is(panel, measurements):
    """Fixed 2026-12-08: names keep every script, marks included."""
    assert "REFUSED" not in measurements.names["संस्कृत शब्द"]
    assert measurements.names["संस्कृत शब्द"].endswith("'संस्कृत_शब्द'")
    assert measurements.names["Español"].endswith("'Español'")
    assert measurements.names["lemas-sánscrito"].endswith("'lemas-sánscrito'")


def test_stopwords_cover_all_three_languages(panel, measurements):
    """Fixed 2026-12-08: English, Spanish and Hindi/Sanskrit function words."""
    from app.knowledge_pack import _STOP_WORDS
    assert not all(word.isascii() for word in _STOP_WORDS), "Spanish/Hindi lists are missing"
    assert measurements.tokeniser["english"]["stopwords_dropped"] > 0
    assert measurements.tokeniser["spanish"]["stopwords_dropped"] > 0
    # The Sanskrit sample sentences contain no function words; the list itself
    # must still carry Hindi/Sanskrit ones for queries that do.
    assert {"की", "को", "में", "और"} <= _STOP_WORDS


def test_embedding_arithmetic_is_right(panel, measurements):
    by_label = {e["label"]: e for e in measurements.embeddings}
    big = by_label["a real English word vocabulary"]
    small = by_label["one vocabulary for all three scripts, character level"]
    assert big["params"] == 40_000 * 64
    assert big["weights"] == "9.8 MB" and big["training"] == "39.1 MB"
    assert small["params"] == 200 * 32
    assert small["weights"] == "25 KB" and small["training"] == "100 KB"
    # Since the ceiling became 10 billion, size is no longer the argument against a
    # word vocabulary — the panel must say so rather than keep the old percentage.
    assert big["share_of_cap"] < 0.1


# ---------------------------------------------------------------------------
# The chair must be deterministic and must follow its own rules
# ---------------------------------------------------------------------------

def test_the_panel_is_deterministic(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    first = panel.to_json(idea, measurements, panel.decide(idea, panel.convene(idea, measurements)))
    second = panel.to_json(idea, measurements, panel.decide(idea, panel.convene(idea, measurements)))
    assert json.loads(first) == json.loads(second)


def test_votes_add_up(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    decision = panel.decide(idea, panel.convene(idea, measurements))
    assert sum(decision.tally.values()) == len(decision.opinions) == len(idea.panel)


def test_a_single_veto_blocks_the_idea_as_described(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    decision = panel.decide(idea, panel.convene(idea, measurements))
    assert any(op.verdict == "DON'T ADD" for op in decision.opinions)
    assert decision.as_described == "NOT APPROVED"
    assert decision.smaller == "APPROVED WITH CONDITIONS"


def test_unanimous_add_now_would_approve_it(panel):
    idea = panel.IDEAS[0]
    opinions = [panel.Opinion(advisor=a.ident, role=a.role, verdict="ADD NOW", headline="yes",
                              evidence=[panel.Ev("because", kind="reasoned")])
                for a in panel.ADVISORS if a.ident in idea.panel]
    decision = panel.decide(idea, opinions)
    assert decision.as_described == "APPROVED"
    assert decision.recommendation.startswith("Build it as described")


def test_conditions_are_deduplicated_and_ordered(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    decision = panel.decide(idea, panel.convene(idea, measurements))
    assert len(decision.conditions) == len(set(decision.conditions))
    flat = [c for op in decision.opinions for c in op.conditions]
    seen: list = []
    for condition in flat:
        if condition not in seen:
            seen.append(condition)
    assert decision.conditions == seen


def test_every_advisor_on_the_panel_exists(panel):
    for idea in panel.IDEAS:
        for ident in idea.panel:
            assert ident in panel.ADVISOR_BY_ID, f"{idea.ident}: unknown advisor {ident}"


def test_render_and_json_both_work_for_every_idea(panel, measurements):
    for idea in panel.IDEAS:
        decision = panel.decide(idea, panel.convene(idea, measurements))
        text = panel.render(idea, measurements, decision)
        assert "THE CHAIR" in text and idea.title in text
        payload = json.loads(panel.to_json(idea, measurements, decision))
        assert payload["idea"]["id"] == idea.ident
        assert payload["opinions"] and payload["conditions"]


def test_the_panel_records_the_argument_the_new_ceiling_retired(panel, measurements):
    idea = panel.IDEA_BY_ID["text-and-lexicons"]
    rendered = panel.render(idea, measurements,
                            panel.decide(idea, panel.with_resolved_citations(panel.convene(idea, measurements))))
    assert "Retired argument" in rendered
    assert "10,000,000,000" in rendered
    assert "memory rule" in rendered
    seller = next(op for op in panel.convene(idea, measurements) if op.advisor == "seller")
    assert any("51.2%" in ev.text for ev in seller.evidence), "the old percentage must stay on the record"


def test_cli_lists_ideas_and_checks_citations(panel):
    assert panel.main(["--list"]) == 0
    assert panel.main(["--check-citations"]) == 0
    assert panel.main(["--idea", "no-such-idea"]) == 2
