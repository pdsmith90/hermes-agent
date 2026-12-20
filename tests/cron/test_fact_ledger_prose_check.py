"""The ledger also judges the prose (2026-10-06, cron review #141).

``_fact_write_ledger`` already states what a job really wrote. Until now the morning briefing — a
model — was the only thing comparing that block with the job's own report. ``_prose_check`` does it
in code: a created or removed fact the response never names is a hidden write (the 2026-08-15 shape,
fid 879 deleted and unmentioned), and a stored/demoted/removed claim beside a fid the store never
touched is a phantom write (the 08-15 "4 removals" shape). Updates the prose summarises by count are
notes, not problems.
"""

import sqlite3

import re

import pytest

from cron.scheduler import _fact_write_ledger, _prose_check
from plugins.memory.holographic.store import MemoryStore

SESSION = "cron_testjob_20261006_031500"
OTHER = "cron_otherjob_20261006_032000"


def _rows(*ids):
    return [{"fact_id": i, "category": "lesson"} for i in ids]


class TestProseCheckPure:
    def test_clean_report_passes(self):
        resp = "Consolidate — 2026-10-06\nWrote fid=3325 (synthesis). Demoted predecessor fid=3273: 0.70 → 0.25."
        problems, notes = _prose_check(resp, _rows(3325), [], _rows(3273), [], [])
        assert problems == []
        assert notes == []

    def test_hidden_delete_is_a_problem(self):
        resp = "Noise pruned: 4 removals (871, 872, 893, 892)."
        problems, _ = _prose_check(resp, [], [], _rows(871, 872), _rows(879), [])
        assert any("removed 879 not named" in p for p in problems)

    def test_claimed_removal_the_store_never_saw_is_a_problem(self):
        resp = "Noise pruned: removed fid 893 and fid 892."
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1
        assert "893" in problems[0] and "892" in problems[0]
        assert "recorded no such write" in problems[0]

    def test_arrow_claim_counts_as_a_claim(self):
        resp = "research: 3274/3275/3276 → researched; follow-up open-q 3327"
        problems, _ = _prose_check(resp, _rows(3327), [], _rows(3274, 3275), [], [])
        assert len(problems) == 1
        assert "3276" in problems[0]

    @pytest.mark.parametrize("chain", ["3371→3375→3377", "fid 3371 -> fid 3375 -> fid 3377"])
    def test_an_id_chain_is_a_lineage_not_a_claim(self, chain):
        # 2026-10-07 consolidate: "Recent project facts (3371→3375→3377 …) are properly chained
        # sequential phases, not duplicates" was read as two arrow claims.
        resp = f"Synthesized fid=3389. Recent project facts ({chain}) are chained phases, not duplicates."
        problems, _ = _prose_check(resp, _rows(3389), [], _rows(3389), [], [])
        assert problems == []

    def test_a_two_id_arrow_is_still_a_claim(self):
        resp = "dream: promoted 3381 → memory-entry 3391"
        problems, _ = _prose_check(resp, _rows(3391), [], [], [], [])
        assert len(problems) == 1 and "3381" in problems[0]

    @pytest.mark.parametrize("ref", ["already stored as fid 1335", "previously stored as fid 1335",
                                     "an already-stored fid 1335"])
    def test_an_already_stored_fid_is_a_reference_not_a_claim(self, ref):
        # 2026-10-08 doc-paper-ingest: "extends an earlier paper (already stored as fid 1335)" named an
        # August fact the run never touched, and was read as the claim "stored 1335".
        resp = f"Stored fids 3430/3431/3432. The new filter extends an earlier paper ({ref})."
        problems, _ = _prose_check(resp, _rows(3430, 3431, 3432), [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("cite", ["Chao 2015 → Guo et al. 2019", "Vernotte 2015 → GRACE-FO",
                                      "Chao et al. 2015 -> Guo 2019", "Swenson & Wahr 2006 → DDK"])
    def test_an_author_year_before_an_arrow_is_a_citation_not_a_claim(self, cite):
        # 2026-10-09 doc-paper-ingest: "The Chao 2015 → Guo et al. 2019 lineage" was read as the
        # claim "→ 2015" (the 10-04 dream report had "Vernotte 2015 → GRACE-FO" the same way).
        resp = f"Stored fids 3467/3468/3469. The {cite} lineage maps onto the methods paper."
        problems, _ = _prose_check(resp, _rows(3467, 3468, 3469), [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("claim", ["Promoted 1983 → memory-entry", "fid 2015 → demoted", "Fid 2015 -> retired"])
    def test_a_year_shaped_fid_before_an_arrow_is_still_a_claim(self, claim):
        problems, _ = _prose_check(f"dream: {claim}.", [], [], [], [], [])
        assert len(problems) == 1 and ("1983" in problems[0] or "2015" in problems[0])

    @pytest.mark.parametrize("lineage", [
        "sparked by a survey paper fid 3507 → Atlas; fid 3508 → fact_store retrieval",
        "the audit pair (fid 3523 → fid 3524)",
    ])
    def test_an_arrow_into_a_topic_or_another_fid_is_a_lineage_not_a_claim(self, lineage):
        # 2026-10-10 dream and 2026-10-11 consolidate (cron review #166): the arrow traced where an idea
        # came from or which fact superseded which; only an arrow into a status, category or trust
        # value states a write.
        resp = f"Stored fid 3510. The idea was {lineage}."
        problems, _ = _prose_check(resp, _rows(3510), [], [], [], [])
        assert problems == []

    def test_bulleted_pairs_under_superseded_header_are_not_claims(self):
        # 2026-10-20 consolidate (cron review #201): bullet items under a superseded header
        resp = """
**STEP 4 — Duplicate merges:** Superseded chains already handled by store:
- 3841 → 3843 → 3844 (pipeline gapfill flank, three-stage correction)
- 3837 → 3839 (spline push status)

**STEP 4b — Cluster synthesis:** Stored fid 3856.
"""
        problems, _ = _prose_check(resp, _rows(3856), [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("resp, ids", [
        # 2026-10-23 review: bf36e4e768 blanked every bullet after any line naming the word, across
        # blank and **bold** lines, so these fabricated arrow claims passed with an empty ledger.
        ("Checked supersession; results:\n- 3990 → researched\n- fid 3991 → promoted", {3990, 3991}),
        ("Superseded:\n- 3837 → 3839\n\n**Verdicts**\n- 3990 → researched", {3990}),
        ("Reviewed 4 pairs:\n- fid 3990 → merged\n- 3991 → 3992", {3990}),
        ("Superseded:\n- 3837 → 3839\n---\n- 3990 → lesson", {3990}),
        ("fid 3800 is superseded by 3801 (no action).\nChanges this run:\n- 3990 → memory-entry", {3990}),
        ("Superseded chains:\n- 3837 → 3839 (fid 3990 → memory-entry)", {3990}),
    ])
    def test_a_lineage_header_blanks_only_the_pairs_its_bullets_open_with(self, resp, ids):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        claimed = {int(n) for n in re.findall(r"→ (\d+)", problems[0])}
        assert claimed == ids, problems

    @pytest.mark.parametrize("retired", [
        # 2026-11-27 dream-and-promote (cron review): the one lineage pair at the end of the retired
        # list made the arrow rule claim every id in it ("claims → 905, → 906, … but the store recorded
        # no such write"); the run wrote 5057-5059 and updated 1317 only.
        "**ALREADY RETIRED (trust < 0.3 or valid_until set — no action):**\n"
        "fids 905, 906, 907, 908, 911, 1463, 1591→1592, 1752, 2154",
        "**Already retired:** fids 905, 906, 1591→1592, 1752",                 # the list on the header line
        "Already retired (no action):\nfids 905, 906, 1591→1592, 1752.",       # a closing period
    ])
    def test_a_list_of_ids_retired_before_the_run_is_not_a_claim(self, retired):
        resp = retired + "\n\n(2) Promoted this run: fid 1317 → memory-entry fid 5057."
        assert _prose_check(resp, _rows(5057), [], _rows(1317), [], [])[0] == []

    @pytest.mark.parametrize("resp, ids", [
        ("Checked:\nfids 905, 1591→1592", {905, 1591}),                           # no settled header
        ("Already retired this run:\nfids 905, 1591→1592", {905, 1591}),          # this run is not before it
        ("Already retired by this job:\nfids 905, 1591→1592", {905, 1591}),
        ("Already retired now:\nfids 905, 1591→1592", {905, 1591}),
        ("Already retired:\nfids 905, 1591→1592 demoted", {905, 1591}),           # a word on the id line
        ("Already retired:\nfids 905, 1591→1592\nfid 3990 → researched", {3990}),  # one line only
        ("Already retired (no action):\nfids 905, 906\n4440 → 4441\n4442 → 4443", {4440, 4442}),
        ("Already retired (no action):\n- fid 905\n4440 → 4441", {4440}),          # not the next line
        ("Already retired:\n4440 → 4441", {4440}),                                 # pairs only
        # 2026-11-27 review of the first version, which blanked such lines under ANY lineage header and
        # made "already retired" a lineage word everywhere: every one of these is a write and stays a claim.
        ("Merged duplicate pairs:\n4440 → 4441, 4442 → 4443", {4440, 4441, 4442}),
        ("Promoted this run (skipping candidates already retired):\nfid 1317 → fid 5057", {1317}),
        ("**Promotions (sources already retired):**\n1317 → 5057; 1318 → 5058", {1317, 1318}),
        ("Previously retired: 4440 → 4441", {4440}),
        ("Retired earlier; merged 4440 → 4441", {4440}),
        ("Merged 2 duplicates (4440 → 4441); 905 already retired.", {4440}),
    ])
    def test_only_that_list_is_exempt(self, resp, ids):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        claimed = {int(n) for n in re.findall(r"→ (\d+)", problems[0])}
        assert claimed == ids, problems

    @pytest.mark.parametrize("head", ["Checked:\n", "Already retired:\n", "**Already retired:** "])
    def test_a_long_fid_list_that_fails_to_match_is_fast(self, head):
        # 2026-11-27 review: the fid token's two \s* split a space two ways, so the arrow rule backtracked
        # 2^n ways on "fid N, fid N, …" with no arrow after it (0.75 s at 20 items, over 5 s at 24)
        import time
        resp = head + ", ".join(f"fid {900 + i}" for i in range(22)) + " (no action)"
        start = time.monotonic()
        _prose_check(resp, [], [], [], [], [])
        assert time.monotonic() - start < 1.0

    @pytest.mark.parametrize("line", [
        # 2026-10-26 consolidate (cron review #218): read as the claim "→ 4071"
        "The OpenCode timeout chain (4071→4013/4062) was already handled by the prior run's correction mechanism.",
        "Correction chains: 4071→4013/4062, 4100 -> 4101.",
    ])
    def test_id_pairs_a_chain_introduces_are_a_lineage_not_a_claim(self, line):
        resp = f"**STEP 4 — Duplicate merges:** None needed. {line}\ncluster synthesis: OpenCode — fid=4078"
        assert _prose_check(resp, _rows(4078), [], [], [], [])[0] == []

    def test_a_chain_does_not_excuse_an_arrow_into_a_status(self):
        problems, _ = _prose_check("Checked the chain; 3990 → researched.", [], [], [], [], [])
        assert len(problems) == 1 and "3990" in problems[0]

    @pytest.mark.parametrize("line", [
        # 2026-11-01 consolidate: the digit in "across 4 facts (" blocked the lineage gap, so the
        # pair was read as the claim "→ 4229"
        "The supersession chain across 4 facts (4229→4232) demonstrates proper state tracking "
        "for multi-step operations.",
        "The supersession chain across 4 fids 4229 -> 4232 was handled by the prior run.",
    ])
    def test_a_chain_pair_after_a_member_count_is_a_lineage_not_a_claim(self, line):
        resp = f"**STEP 6 — Queue hygiene:** None needed. {line}\ncluster synthesis: LightRAG — fid=4236"
        assert _prose_check(resp, _rows(4236), [], [], [], [])[0] == []

    @pytest.mark.parametrize("claim", [
        "The supersession chain across 4 facts stored 4229 → 4232.",
        "wrote fact 4229 → 4232",
    ])
    def test_a_member_count_does_not_excuse_a_write_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "4229" in problems[0], problems

    def test_a_pair_after_a_blanked_chain_on_a_supersession_line_is_lineage(self):
        # 2026-12-18 consolidate-synthesize, word for word: the chain blanks first, leaving its
        # gloss between "chains" and the second pair, 60 characters past the lineage word; the
        # arrow rule read it as the phantom claim "→ 3641".
        resp = ("**STEP 4 — Duplicate merges:** 0. Supersession chains already handled by prior runs: "
                "fid 5571→5576→5578 (NEST figure states), fid 3641→5573 "
                "(satellite-count experiment redesign).")
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="consolidate-synthesize")
        assert problems == [], problems

    def test_a_lineage_gap_with_a_stop_word_stays_a_claim(self):
        # 2026-12-18 review: a first-person word in the gap vetoes the lineage reading, so the
        # stop word errs toward reporting a claim rather than blanking a write.
        resp = "The supersession chain we documented earlier: 4600 → 4601"
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert "4600" in problems[0], problems

    def test_a_lineage_gap_stops_before_the_next_comma_run(self):
        # 2026-12-18 review: the first pair and its comma-run blank as lineage; a later pair in
        # the same sentence, after a stop word and a claim verb, survives the veto and is caught.
        resp = "Supersession chain handled earlier: 4600 → 4601, and this run merged 4700 → 4701."
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert "4700" in problems[0] and "4600" not in problems[0], problems

    def test_a_clause_break_inside_the_lineage_gap_is_not_lineage(self):
        # 2026-12-18 review: the gap used to span a clause break silently; it now refuses one,
        # so the pair after the semicolon is read as a claim (new behavior, previously silent).
        resp = "Already resolved earlier; 4600 → 4601"
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert "4600" in problems[0], problems

    @pytest.mark.xfail(
        reason="accepted false-negative: a stop-free 26-64 char lineage gap blanks the pair",
        strict=True,
    )
    def test_a_stop_free_lineage_gap_past_the_limit_is_an_accepted_hole(self):
        # 2026-12-18 review: the widened gap is documented as an accepted hole — no stop word, no
        # clause break, so the pair blanks silently though it states a merge. Pinned as the
        # DESIRED behavior (one problem naming 4600), xfail while the hole stands.
        resp = ("Supersession chains verified against the store earlier, plus one new merge — "
                "4600 → 4601 collapsed the duplicate.")
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert "4600" in problems[0], problems

    def test_pairs_under_a_markdown_lineage_heading_are_not_claims(self):
        resp = "### Superseded pairs\n- 3125 → 3126\n- fid 3156 → fid 3157 (duplicate wording)\n"
        assert _prose_check(resp, [], [], [], [], [])[0] == []

    @pytest.mark.parametrize("claim, fid", [
        # 2026-10-23 review: only derivation nouns name a source fact; any other noun is the fact
        ("Merged duplicates of fid 3990 into fid 3991.", 3990),
        ("Bumped confidence of fid 3990.", 3990),
        ("Updated both of fids 3990 and 3991.", 3991),
        # a negation inside an aside qualifies the write instead of denying it
        ("Stored (no duplicate) fid 3990.", 3990),
        ("Created, not merged, fid 3990.", 3990),
    ])
    def test_a_non_derivation_noun_or_a_negated_aside_is_still_a_claim(self, claim, fid):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and str(fid) in problems[0], problems

    @pytest.mark.parametrize("resp", [
        # 2026-10-23 review: the verb as an adjective for an existing fact
        "Checked against stored facts; fid 3832 still holds.",
        "Topic covered by stored fid 3832 from 10-19; no new write.",
        "originally created fid 3832 on 10-19, nothing new tonight",
        "Deleted copies of fid 3990 were other facts' duplicates",
    ])
    def test_an_adjectival_verb_names_an_existing_fact(self, resp):
        assert _prose_check(resp, [], [], [], [], [])[0] == []

    @pytest.mark.parametrize("claim", ["fid 3326 → 0.55", "3274 → CONFIRMED", "fid 3301 -> parked",
                                       "AGED fid=3511 -> attempted-once", "Duplicate merge: fid 3517 → fid 3495"])
    def test_an_arrow_into_a_status_or_trust_is_still_a_claim(self, claim):
        problems, _ = _prose_check(f"research: {claim}.", [], [], [], [], [])
        assert len(problems) == 1

    @pytest.mark.parametrize("value", ["N=128→0.361", "N = 128 → 0.361", "λ≈500 -> 2500", "n≤128→0.4"])
    def test_a_number_after_a_math_operator_is_a_value_not_an_id(self, value):
        # 2026-10-14 memory-verify: "degree sweep numbers N=16→0.401 through N=128→0.361" quoted a
        # fact's numbers and was read as the claim "→ 128".
        resp = f"fid 2106: verified — all specifics ({value}) occur in the source note"
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="memory-verify")
        assert problems == []

    @pytest.mark.parametrize("value", ["TICK_MS 220→1000", "cache_ram: 8192 -> 0", "max_tokens 4096 → 8192"])
    def test_a_setting_before_a_value_change_is_not_an_id(self, value):
        # 2026-10-17 memory-verify, word for word apart from the setting under test
        resp = (f"fid 3756: verified — all specifics (opencode.db path, `/opencode`, {value}, "
                "v0.2.1 10-16 15:20) present in source note")
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="memory-verify")
        assert problems == []

    @pytest.mark.parametrize("claim", ["fact_id 3381 → 3391", "merged 3381 → 3391", "tick 220 → 1000"])
    def test_an_arrow_without_a_setting_name_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and ("3381" in problems[0] or "220" in problems[0])

    @pytest.mark.parametrize("change", ["619→577 chars", "619→577 char truncation",
                                        "context grew 4096 -> 8192 tokens", "coverage 61→57%"])
    def test_a_size_or_percentage_change_is_not_an_id(self, change):
        # 2026-10-21 daily-review and consolidate-synthesize quoting a fact_store repair log line
        # ("619 chars -> 577"): "619→577 chars" was read as the claim "fid 619 →".
        resp = f"Stored fid 3900. The log shows {change} for one call."
        problems, _ = _prose_check(resp, _rows(3900), [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("measure", [
        "Flicker 194→2 / 249→2 pairs",
        "flicker drops 194→2 pairs, max jump 6.5→1.9 dex",
        "cell jumps 10,542→185 / 13,668→170",
    ])
    def test_a_measurement_before_an_arrow_is_not_an_id(self, measure):
        # 2026-11-13 memory-verify: the frame-fix note's "194→2 pairs" (a flicker count) was read as the
        # claim "→ 194". A bare number before an arrow is a fid only when the target has an id's shape
        # (3+ digits) or a decimal point; a fid token or "trust" still admits any number. The same note's
        # "10,542→185" is a count with a thousands separator, so its "542" tail is not an id either.
        resp = f"fid 2264: verified — source note confirms the union mask, {measure}."
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="memory-verify")
        assert problems == []

    @pytest.mark.parametrize("value", [
        "context budget evolution (16384→65536)",
        "context budget saga (16384→65536, parallel 1→4→2)",
    ])
    def test_a_tight_number_range_in_a_parenthesis_is_a_value_not_an_id(self, value):
        # 2026-12-02 consolidate-synthesize, word for word: the pepperocr-vl synthesis and the report's
        # "strongest new insight" line both carried "(16384→65536)" and were read as the claim
        # "→ 16384"; the run wrote fid 5180 and nothing else.
        resp = f"Stored fid=5180 covering deployment, orphan recovery, {value}, failure resolutions."
        problems, _ = _prose_check(resp, _rows(5180), [], [], [], [], job_name="consolidate-synthesize")
        assert problems == [], problems

    @pytest.mark.parametrize("claim, ids", [
        ("promoted 1317→5057", {1317}),                      # tight, but outside a parenthesis
        ("the duplicate (4440 → 4441) was merged", {4440}),  # spaced: an id pair
        ("the duplicates (4900 → 4901, 4902 → 4903)", {4900, 4902}),
        ("handled (fids 4690→4827)", {4690}),                # a fid token inside the parenthesis
        ("then merged (4440→4441)", {4440}),                 # a claim verb leads into it
        ("Stored fid 6001 after the sweep.", {6001}),        # a plain phantom claim
    ])
    def test_a_value_parenthesis_does_not_excuse_a_write_claim(self, claim, ids):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1, problems
        for fid in ids:
            assert str(fid) in problems[0], problems

    @pytest.mark.parametrize("claim", ["fid 194 → merged", "fact 194 -> demoted", "3381 → 3391 superseded",
                                       "fid 3381, 3391 → merged"])
    def test_a_named_fid_beside_an_arrow_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "recorded no such write" in problems[0]

    @pytest.mark.parametrize("claim", ["promoted 3381 → memory-entry 3391", "fid 3517 → fid 3495",
                                       "3381 → 3391 superseded", "fid 619 → 577 chars"])
    def test_an_arrow_that_only_looks_like_a_unit_change_is_still_a_claim(self, claim):
        problems, _ = _prose_check(f"dream: {claim}.", [], [], [], [], [])
        assert len(problems) == 1

    @pytest.mark.parametrize("claim", ["> 3274 → CONFIRMED", "research: 3274 → CONFIRMED (n = 12)"])
    def test_a_bare_id_after_a_blockquote_or_beside_a_value_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "3274" in problems[0]

    @pytest.mark.parametrize("quoted", [
        '"session\'s worktrees and branches are removed" not stated by cited fids 3631 or 3632',
        '“the duplicate was merged” per fid 3631',
        'the note says "stored fid 3631 and demoted fid 3632" verbatim',
    ])
    def test_a_verb_inside_quoted_text_is_a_quotation_not_a_claim(self, quoted):
        # 2026-10-14 memory-verify: a re-queue line quoted a fact's wording ("… branches are removed")
        # and the 25-char gap after the verb ran past the closing quote into "cited fids 3631".
        resp = f"host/ring-review-note (fid 3608): re-queued — {quoted}"
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="memory-verify")
        assert problems == []

    def test_the_whole_10_14_memory_verify_report_is_clean(self):
        resp = (
            "Memory Verify — generated 2026-10-14\n\n"
            "fid 2105: verified — flagged specific \"/0.5/0.93031\" IS in the source note line 66\n"
            "fid 2106: verified — all specifics (structural proof, degree sweep numbers N=16→0.401 through "
            "N=128→0.361, 60-sat crossover) occur in the source note\n\n"
            "host/ring-review-note-2026-10-12 (fid 3608): re-queued — \"session's worktrees and "
            "branches are removed\" not stated by cited fids 3631 or 3632\n")
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="memory-verify")
        assert problems == []

    @pytest.mark.parametrize("claim", ['Stored fid 3631 ("worktree cleanup lesson").',
                                       'removed fid 3631 — "stale"',
                                       'a stray " quote, then removed fid 3631'])
    def test_a_claim_outside_quotes_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "3631" in problems[0]

    def test_a_bracketed_fid_marker_is_a_tag_not_a_claim(self):
        # 2026-12-02 dream-and-promote, word for word: the report read one of the prompt's own
        # "[promoted fid=N]" markers back out of MEMORY.md and was flagged for "promoted 956"; the run
        # created 5181/5182 and updated 968, 2829, 3179.
        resp = ('**promoted-tag restored**: fid 968 (max_tokens-vs-reasoning-budget trap) — was in '
                'MEMORY.md with `[promoted fid=956]` marker but missing the "promoted" tag; restored.')
        problems, _ = _prose_check(resp, [], [], _rows(968), [], [], job_name="dream-and-promote")
        assert problems == [], problems

    def test_a_claim_beside_a_bracketed_marker_is_still_a_claim(self):
        problems, _ = _prose_check("Restored the tag for `[promoted fid=956]`; stored fid 1234.",
                                   [], [], [], [], [])
        assert len(problems) == 1 and "1234" in problems[0] and "956" not in problems[0], problems

    def test_an_unclosed_quote_does_not_hide_the_rest_of_the_report(self):
        # a lone " (inches, a typo) must not blank the lines after it
        resp = 'Panel is 30" wide.\nremoved fid 3631 and fid 3632'
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1 and "3631" in problems[0] and "3632" in problems[0]

    @pytest.mark.parametrize("resp", [
        # 2026-10-16 doc-paper-ingest, word for word except the project name
        "Project doc check: Project-Alpha FINAL_STATUS.md confirms implementation is 100% complete. "
        "Already well-captured in stored facts (fids 755, 817) — no update needed.",
        # 2026-10-05 daily-review
        "**Lessons stored:** None new — fid 3257 (repeat_penalty fix) and fid 3252 (JSON parse) cover it",
        "removed nothing; fid 3631 stays",
        # 2026-10-23 consolidate-synthesize: the negation sits right BEFORE the verb (cron review #198)
        '- fid 3853 (3d, provider-health/Gemini attribution): no stored fact answers it; '
        'fid 3832 confirms "not done" → left open.',
        "never created fid 3833; not updated fid 3834",
        # 2026-11-17 daily-review: "None added — fid 4416"
        "PART D — Open question\nNone added — fid 4416 (Antigravity baseline) remains the active open question",
        # 2026-11-18 daily-review: "No lessons stored today — fid 1208"
        "No lessons stored today — fid 1208 covers the Telegram cluster",
        "- No new lessons stored today — fid 1208 covers it",
        "PART C — Open questions:\nNo open questions queued — fid 1234 remains open",
    ])
    def test_a_verb_after_in_or_a_negated_verb_names_existing_facts(self, resp):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("resp", [
        # 2026-12-20 consolidate-synthesize (cron review #337): 5656 was daily-review's write that night
        "**Open questions queued:** 0 new (fid 5656 covers the remaining gap; no additional gaps identified).",
        "Lessons stored: 0 — fid 3257 already covers it",
        "Facts removed: zero; fid 3631 stays",
    ])
    def test_a_zero_count_after_the_verb_names_existing_facts(self, resp):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("claim, fid", [
        ("bumped helpful 0 → 1 on fid 3990", "3990"),
        ("Stored: 03 new, fid 3743", "3743"),
        ("stored 05 papers as fid 3741", "3741"),
        ("Queued: 0 new hypotheses, then stored fid 3742", "3742"),
    ])
    def test_a_non_zero_or_later_verb_is_still_a_claim(self, claim, fid):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and fid in problems[0] and "recorded no such write" in problems[0]

    @pytest.mark.parametrize("claim", [
        "bumped fid 3316 (shared-scratchpad lesson already stored)",  # 2026-10-06: a real phantom bump
        "stored facts 3740, 3741 from tonight's papers",
        "Fixed: stored fid 3740 in facts about GRACE",
        "No duplicates; stored fid 3741",
    ])
    def test_a_plain_or_attributive_free_verb_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "recorded no such write" in problems[0]

    def test_a_bare_stored_as_fid_is_still_a_claim(self):
        problems, _ = _prose_check("The earlier paper is stored as fid 1335.", [], [], [], [], [])
        assert len(problems) == 1 and "stored 1335" in problems[0]

    def test_slash_and_comma_lists_are_split(self):
        resp = "doc-paper-ingest: stored fids 3323/3324, updated fid 3272"
        problems, notes = _prose_check(resp, _rows(3323, 3324), [], _rows(3272), [], [])
        assert problems == [] and notes == []

    def test_a_verb_before_a_noun_and_of_names_the_source_fact(self):
        """2026-10-18 consolidate (cron review #173): "fid 3472 (memory-entry, promoted copy of fid 3464)
        updated to reference the full lesson at fid 3464" — 3464 is what 3472 was copied FROM, and the
        only write to it that night was another job's. A property of the fact itself is the fact:
        "bumped trust of fid 3464" still claims a write to 3464."""
        resp = ("- **Hook guard memory-entry:** fid 3472 (memory-entry, promoted copy of fid 3464) updated "
                "to reference the full lesson at fid 3464 instead of carrying a stale trust stamp.")
        problems, _ = _prose_check(resp, [], [], _rows(3472), [], [])
        assert problems == []
        problems, _ = _prose_check("Bumped trust of fid 3464 to 1.0.", [], [], [], [], [])
        assert any("bumped 3464" in p for p in problems)

    @pytest.mark.parametrize("ref", ["to reference", "to cite", "to point at", "to point to",
                                     "now referencing", "citing", "pointing to"])
    def test_a_fid_after_a_reference_phrase_is_the_target_not_the_object(self, ref):
        # 2026-10-25 consolidate-synthesize (cron review #215), word for word apart from the phrase
        resp = ("- **Stale notes corrected**: fids 4005 and 4006 both contained \"likely hallucinated\" "
                f"notes. Updated both {ref} fid 3936 as the existing paper.")
        problems, _ = _prose_check(resp, [], [], _rows(4005, 4006), [], [])
        assert problems == []

    @pytest.mark.parametrize("claim, ledger, ids", [
        ("Updated fid 3936 to reference fid 4005.", [], {3936}),
        ("Updated 3936 to reference fid 4005.", [], {3936}),
        ("Updated fids 4005 and 4006 to reference fid 3936.", [4005], {4006}),
        ("Updated 4005 and 4006 to reference fid 3936.", [4005], {4006}),
        ("Updated both to reference fid 3936; stored fid 4100.", [], {4100}),
    ])
    def test_the_objects_before_a_reference_phrase_are_still_claims(self, claim, ledger, ids):
        problems, _ = _prose_check(claim, [], [], _rows(*ledger), [], [])
        assert len(problems) == 1, problems
        assert {int(n) for n in re.findall(r"(?:updated|stored) (\d+)", problems[0])} == ids, problems

    @pytest.mark.parametrize("narration", [
        # 2026-10-25 weekly-trace-mining (cron review #215): fid 3997 was another session's write (10-23)
        "Three last-error traces checked: docs-sync (a7d41c09e2f5) finished — merged via the SSH-push "
        "workaround; corpus-build (3f2a9c1d7b04) recovered from the approval block and stored fact 3997.",
        "- corpus-build (3f2a9c1d7b04) stored fact 3997",
        "Trace 3f2a9c1d7b04 recovered and stored fid 3997.",
    ])
    def test_a_traced_session_as_the_subject_narrates_its_write(self, narration):
        problems, _ = _prose_check(narration, [], [], [], [], [], job_name="weekly-trace-mining")
        assert problems == []

    @pytest.mark.parametrize("claim", [
        "Stored fact 4100.",
        "Checked corpus-build (3f2a9c1d7b04) and stored fact 4100.",
        "corpus-build (3f2a9c1d7b04) failed and I stored fact 4100.",
        "corpus-build (3f2a9c1d7b04) failed, then stored fact 4100.",
        "trace 3f2a9c1d7b04: stored fact 4100",
        "In trace 3f2a9c1d7b04 I stored fact 4100.",
        "Session 3f2a9c1d7b04 stored fact 3997 and we updated fid 4100.",
        "corpus-build (3f2a9c1d7b04) is clean; stored fact 4100.",
    ])
    def test_the_runs_own_write_beside_a_traced_session_is_still_a_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [], job_name="weekly-trace-mining")
        assert len(problems) == 1 and "4100" in problems[0] and "3997" not in problems[0], problems

    def test_unnamed_updates_are_a_note_not_a_problem(self):
        resp = "Claude Memory Distill — 3 notes → 3337/3338/3339; updated 8"
        problems, notes = _prose_check(resp, _rows(3337, 3338, 3339), [], _rows(1789, 1999, 2000, 2031, 2032, 3334, 3335, 3336), [], [])
        assert problems == []
        assert notes and notes[0].startswith("8 update(s) not named")

    def test_hidden_create_is_a_problem(self):
        problems, _ = _prose_check("[SILENT]", _rows(3400), [], [], [], [])
        assert problems == ["created 3400 not named in the response"]

    def test_the_briefing_may_describe_other_jobs_writes(self):
        resp = "- daily-review: stored fid 3320 (ACTIVITY), fid 3321 (lesson)\n- consolidate: demoted fid 3273 below floor"
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="morning-briefing")
        assert problems == []
        problems, _ = _prose_check(resp, [], [], [], [], [], job_name="dream-and-promote")
        assert problems and "recorded no such write" in problems[0]

    def test_a_number_inside_a_bigger_number_does_not_count_as_named(self):
        problems, _ = _prose_check("context 163840 tokens; 3840 chars", _rows(384), [], [], [], [])
        assert problems == ["created 384 not named in the response"]

    @staticmethod
    def _claimed(problems):
        return {int(n) for p in problems for n in re.findall(r"\b[a-z-]+ (\d+)", p.split(" but ")[0])}

    @pytest.mark.parametrize("claim", [
        # the run's own write after a traced session's clause (arrow, spaced hyphen, aside, "then"/"so")
        "- corpus-build (3f2a9c1d7b04) recovered from the approval block -> stored lesson fid 4100",
        "- corpus-build (3f2a9c1d7b04) recovered from the approval block \u2192 stored lesson fid 4100",
        "- corpus-build (3f2a9c1d7b04) hit the approval block again - stored lesson fid 4100",
        "- corpus-build (3f2a9c1d7b04) failed again (stored lesson fid 4100)",
        "corpus-build (3f2a9c1d7b04) failed then stored fact 4100 as a lesson.",
        "corpus-build (3f2a9c1d7b04) failed so stored fact 4100 as a lesson.",
        # a short commit hash or hex word in parentheses is not a traced session
        "Commit (a6b475d694) updated fid 4100 per the fix.",
        "Cleanup (deadbeef01) removed fid 4100.",
        "- **corpus-build (3f2a9c1d7b04)**: stored fact 4100",
        "> corpus-build (3f2a9c1d7b04) failed and stored fact 4100",
        "He said \"stored fact 3997\" but we stored fact 4100.",
    ])
    def test_a_traced_session_lookalike_does_not_hide_the_runs_write(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [], job_name="weekly-trace-mining")
        assert 4100 in self._claimed(problems), problems

    @pytest.mark.parametrize("claim, rows, ids", [
        # a reference word is not a reference target unless a fid follows it
        ("Added a lesson citing it as fid 4100.", [], {4100}),
        ("Stored lesson citing #215: fid 4100.", [], {4100}),
        ("Updated the cross-referencing fact 4100.", [], {4100}),
        ("Updated 4100 to point at fid 3936.", [], {4100}),
        ("Merged 4100/4101 to cite fid 3936.", [], {4100, 4101}),
        ("Bumped trust of 4100 citing fid 3936.", [], {4100}),
        ("Updated fids 4005, 4100 to reference fid 3936.", [4005], {4100}),
        ("Updated both to reference fid 3936; also stored fact 4100.", [4005, 4006], {4100}),
        ("Bumped fid 3316 to 0.7.", [], {3316}),
    ])
    def test_a_reference_lookalike_does_not_hide_a_write(self, claim, rows, ids):
        problems, _ = _prose_check(claim, [], [], _rows(*rows), [], [])
        assert ids <= self._claimed(problems), problems
        assert 3936 not in self._claimed(problems), problems


    def test_a_parenthesised_pair_on_a_lineage_line_is_lineage(self):
        # 2026-11-06 consolidate-synthesize (cron review #260), word for word: the chains blank first, then
        # "(4440 → 4441)" sits 28 characters after "chain" — past the 25-char gap — and was read as "→ 4440".
        resp = ("STEP 3 — Contradictions resolved this run: none.\nAlready resolved earlier: shellcheck chain "
                "(4092 → 4411 → 4443), GRACE-Spline gapfill chain (4365 → 4445 → 4446), dispatch reassessment "
                "(4440 → 4441). All supersessions verified with valid_until set and trust at floor.")
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("claim", [
        "Supersession chain ( ) handled; then the two dispatch facts were merged (4440 → 4441).",
        "dispatch reassessment (4440 → 4441) in this run",
    ])
    def test_a_verb_into_the_parenthesis_or_no_lineage_word_keeps_the_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "4440" in problems[0], problems

    @pytest.mark.parametrize("branch", ["to main", "into pds", "onto master", "to upstream"])
    def test_a_git_merge_to_a_branch_is_not_a_store_merge(self, branch):
        # 2026-11-06 consolidate-synthesize (cron review #260): a fact's title repeated in the inventory
        resp = f"Active entities: GRACE-Spline gapfill (merged {branch}, fid 4446). Three new papers ingested."
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == []

    def test_a_merge_into_a_fid_is_still_a_claim(self):
        problems, _ = _prose_check("Duplicates merged into fid 4446.", [], [], [], [], [])
        assert len(problems) == 1 and "merged 4446" in problems[0], problems

    def test_a_pair_before_a_lineage_noun_is_lineage(self):
        # 2026-11-09 consolidate-synthesize, word for word: the noun FOLLOWS the pair, so the rules keyed on
        # a lineage word before it missed it and the line was read as the claim "→ 4500".
        resp = ("STEP 3 — Contradictions resolved this run: 0 contradictions found. fid 4500 → fid 4531 "
                "supersession was already resolved earlier by the antigravity-client session (valid_until set, "
                "superseded_by=4531).")
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("line", [
        # 2026-11-19 consolidate-synthesize (cron review #278), word for word:
        # category token before target id in parenthesised lineage pair
        "- already resolved earlier by fid 4827: Hocke & Schlegel citation (fid 4690 → LESSON 4827)",
        "- already resolved earlier by fid 4828: experiment prioritization (fid 4725 → LESSON 4828)",
        "- already resolved earlier by fid 4826: model evaluation campaign misattribution (fid 4813 → LESSON 4826)",
        # comma-separated list of pairs inside parens on a line that names resolved/resolution
        "- Closed: 3 items resolved earlier by antigravity-client (fids 4690→4827, 4725→4828, 4813→4826).",
    ])
    def test_parenthesised_category_pair_or_comma_list_on_resolved_line_is_lineage(self, line):
        problems, _ = _prose_check(line, [], [], [], [], [])
        assert problems == []

    @pytest.mark.parametrize("line", [
        # "resolved" alone names no lineage (2026-11-20 review): a consolidate job reports its own
        # merges with that word, so each of these claims a write the empty ledger does not carry.
        "Resolved: fid 4600 → fid 4601",
        "Resolved duplicates: 4690 → 4827, 4725 → 4828",
        "Duplicate resolution: 4690 → 4827",
        "- Resolved duplicates (4900 → 4901, 4902 → 4903)",
        "4500 → 4501 resolution complete: merged both into LESSON 4502",
        "Contradictions resolved this run:\n- 4690 → 4827 (citation)\n- 4725 → 4828 (prioritization)",
        "## Contradictions resolved this run\n- fid 4690 → LESSON 4827",
        # a settled-earlier phrase that goes on to name this run is this run's own work
        "Resolved earlier this run: fid 4600 → fid 4601",
        "Already resolved in this run (4600 → 4601)",
        "Already resolved (this run): 4600 → 4601",
        "Already resolved in the current run: 4600 → 4601",
        "Resolved earlier during the session: 4600 → 4601",
        "Already resolved tonight: 4600 → 4601",
        "Already resolved tonight by merging 4600 → 4601",
        "Resolved earlier today by this job: 4600 → 4601",
        # the 25-char gap is measured from "resolved", so a later claim on the line stays one
        "Already resolved earlier, and tonight I merged 4600 → 4601",
        "Resolved previously; this time collapsed 4600 → 4601",
    ])
    def test_a_resolved_line_that_names_this_runs_own_work_stays_a_claim(self, line):
        problems, _ = _prose_check(line, [], [], [], [], [])
        assert any("but the store recorded no such write" in p for p in problems), problems

    @pytest.mark.parametrize("line", [
        "Already resolved earlier: 4690 → 4827",
        "- previously resolved by the deep review (fid 4690 → LESSON 4827)",
        "Resolved earlier today by another session (fids 4690→4827, 4725→4828).",
        "- Resolved earlier this week by another session (fids 4690→4827, 4725→4828).",
        "Previously resolved this morning by the deep review (fid 4690 → LESSON 4827)",
        "Already resolved earlier:\n- 4690 → 4827 (citation)\n- 4725 → 4828 (prioritization)",
    ])
    def test_a_resolution_dated_before_this_run_is_lineage(self, line):
        problems, _ = _prose_check(line, [], [], [], [], [])
        assert problems == []

    def test_a_this_run_resolution_the_ledger_carries_is_not_a_problem(self):
        text = "Contradictions resolved this run:\n- 4690 → 4827 (citation)"
        problems, _ = _prose_check(text, [], [], [], [], [])
        assert problems == ["claims → 4690 but the store recorded no such write"]
        problems, _ = _prose_check(text, [{"fact_id": 4827}], [], [{"fact_id": 4690}], [], [])
        assert problems == []

    @pytest.mark.parametrize("claim", [
        "Then merged 4440 → 4441 chain members into one.",
        "fid 4440 → fid 4441 superseded tonight.",
    ])
    def test_a_verb_into_the_pair_or_a_verdict_after_it_keeps_the_claim(self, claim):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1 and "4440" in problems[0], problems

    @pytest.mark.parametrize("resp", [
        # 2026-11-10 session-distill (names replaced by stand-ins): "4430-4438" let the id list back off to "443" (the next
        # character is then a digit, not "-"), and the run was flagged for the claim "stored 443".
        "opencode@host ses_0a1b2c3d (2026-11-05): nothing durable (turns 1-7) — review + fixes; self-stored as "
        "fids 4430-4438, 4447, 4450-4451. Turns 8-12 arrive in a later run.",
        # the same back-off turned a date into an id: "2026-11-09" was read as fid 202
        "Created facts 2026-11-09 through the evening session.",
    ])
    def test_a_range_or_a_date_is_never_read_as_its_leading_digits(self, resp):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == [], problems

    @pytest.mark.parametrize("ref", ["self-stored as fids 4413, 4414", "Self-stored as fid 4413"])
    def test_a_self_stored_fid_is_another_writers_not_a_claim(self, ref):
        # 2026-11-10 session-distill: "<session>: nothing durable — …; self-stored as fids 4413, 4414" names the
        # facts the distilled session wrote itself, days before this run.
        resp = f"opencode@host ses_1a2b3c4d (2026-11-04): nothing durable — config sync + hook check; {ref}"
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert problems == [], problems

    def test_a_queued_as_fid_pointer_is_a_cross_reference(self):
        # 2026-12-03 daily-review, verbatim: 5176 is an open question an earlier run had created — the
        # sentence opens "No new open questions" and the report's own table names 5209/1208 — so
        # "queued as fid=5176" was read as a phantom write. The explicit = token marks it a pointer.
        resp = ("**ACTIVITY: stored fid=5209**\n\n"
                "Updated fid=1208 with this recurrence.\n\n"
                "| Action | Fid | Detail |\n|--------|-----|--------|\n"
                "| add | 5209 | ACTIVITY 2026-12-02 rollup |\n"
                "| update | 1208 | Telegram lesson + Dec 2 recurrence |\n\n"
                "No promote-candidate nominations — existing candidates (fids 918, 820, 1208) already tagged. "
                "No new open questions — LightRAG contention investigation is ongoing work tracked by fid=1161; "
                "jstars2026 review status queued as fid=5176.")
        problems, notes = _prose_check(resp, _rows(5209), [], _rows(1208), [], [], job_name="daily-review")
        assert problems == [], problems
        assert notes == []

    def test_a_provenance_chain_into_a_category_fid_is_not_a_promotion(self):
        # 2026-12-03 dream-and-promote, verbatim: the arrows name the facts the hypotheses came FROM
        # (5211/5212 were other jobs' writes that night), and the target is a fid reference, not a result.
        resp = ("**fid 5213** — \"HYPOTHESIS: Chakraborty\" — Paper-sparked (fid 5212 → project fid 4917). "
                "Test: implement ECE with AGW-neutral-perturbation forcing.\n"
                "**fid 5214** — \"HYPOTHESIS: AgentRoom's\" — Paper-sparked (fid 5211 → lesson fid 4068). "
                "Test: instrument llama-swap with claim/release hooks.")
        problems, _ = _prose_check(resp, _rows(5213, 5214), [], _rows(1710), [], [],
                                   job_name="dream-and-promote")
        assert problems == [], problems

    def test_a_queued_under_fid_pointer_is_a_cross_reference(self):
        # 2026-12-03 review of the "as"/"by" pointer rule: the daily-review sentence with another
        # cross-reference word ("under") was still read as a phantom write of 5176. The = token decides;
        # the intro word is only a hint, so the same sentence must pass.
        resp = ("**ACTIVITY: stored fid=5209**\n\n"
                "Updated fid=1208 with this recurrence.\n\n"
                "| Action | Fid | Detail |\n|--------|-----|--------|\n"
                "| add | 5209 | ACTIVITY 2026-12-02 rollup |\n"
                "| update | 1208 | Telegram lesson + Dec 2 recurrence |\n\n"
                "No promote-candidate nominations — existing candidates (fids 918, 820, 1208) already tagged. "
                "No new open questions — LightRAG contention investigation is ongoing work tracked to fid=1161; "
                "jstars2026 review status queued under fid=5176.")
        problems, notes = _prose_check(resp, _rows(5209), [], _rows(1208), [], [], job_name="daily-review")
        assert problems == [], problems
        assert notes == []

    def test_a_promotion_arrow_into_a_category_fid_is_not_a_claim(self):
        # Accepted trade from the 2026-12-03 arrow guard: a category word followed by "fid N" names what
        # the promotion points AT, so "promoted 1234 → lesson fid 8888" is a pointer into 8888, not a
        # write of 1234. The store row for 8888 keeps the target named; nothing claims 1234.
        problems, _ = _prose_check("Promoted 1234 → lesson fid 8888.", [], [], _rows(8888), [], [])
        assert problems == [], problems

    def test_a_write_attributed_to_another_session_is_a_pointer(self):
        # 2026-12-04 consolidate-synthesize, verbatim: fid 5237 was created at 00:26 by an opencode
        # session, three hours before the run, so "the session that created fid 5237" is not this run's
        # claim. The run itself created 5244 and updated 5057; the sibling sentence already passed.
        resp = ("fid 5236 already superseded by fid 5237 (resolved earlier this session, not this run's work)\n"
                "The open question was already resolved earlier by the session that created fid 5237.\n"
                "Stored fid 5244 as the new synthesis.")
        problems, _ = _prose_check(resp, _rows(5244), [], _rows(5057), [], [], job_name="consolidate-synthesize")
        assert problems == [], problems

    @pytest.mark.parametrize("sentence", [
        "already resolved earlier by the session that created fid 5237",
        "fixed by the run that wrote fid 5237",
        "the earlier session that first created fid 5237 covers it",
        "seen by the job which stored 5237 and 5238",
    ])
    def test_an_attributed_subject_exempts_its_fid(self, sentence):
        problems, _ = _prose_check(sentence, [], [], [], [], [])
        assert problems == [], problems

    @pytest.mark.parametrize("sentence, ids", [
        ("created fid 5237", {5237}),
        ("queued fid 5237", {5237}),
        ("stored fid 5237", {5237}),
        ("the session that I created fid 5237", {5237}),
        ("stored as fid 1335", {1335}),
        ("promoted 1234 → lesson", {1234}),
        ("the session that created fid 5237 and I stored fid 5238", {5238}),
        ("the session that failed and I created fid 5237", {5237}),
        ("this run that created fid 5237", {5237}),
        ("the session that created fid 5237. Created fid 5238", {5238}),
    ])
    def test_an_unattributed_write_claim_still_flags(self, sentence, ids):
        problems, _ = _prose_check(sentence, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert ids <= {int(n) for n in re.findall(r"\d+", problems[0].split(" but ")[0])}

    @pytest.mark.parametrize("claim, ids", [
        ("stored as fid 5231", {5231}),
        ("promoted 1234 → lesson", {1234}),
        ("fid 5212 → project", {5212}),
        ("queued fid 5231 as a new open question", {5231}),
    ])
    def test_the_same_shapes_without_the_pointer_token_stay_claims(self, claim, ids):
        problems, _ = _prose_check(claim, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert "recorded no such write" in problems[0]
        assert ids <= {int(n) for n in re.findall(r"\d+", problems[0].split(" but ")[0])}

    def test_a_fid_range_names_the_ids_inside_it(self):
        # 2026-12-08 claude-memory-distill (note names replaced): the run created 5336 to 5341 and the
        # report named them as two ranges, so 5337 and 5338 read as hidden creates.
        resp = ("host/project/editor-audit: 4 added (fids 5336-5339), 1 bumped (fid 4710)\n"
                "host/tools/cron-defects: 2 added (fids 5340-5341), 1 bumped (fid 1666)")
        problems, notes = _prose_check(resp, _rows(5336, 5337, 5338, 5339, 5340, 5341), [],
                                       _rows(1666, 4710), [], [], job_name="claude-memory-distill")
        assert problems == [], problems
        assert notes == [], notes

    @pytest.mark.parametrize("resp", [
        "3 new papers (fids 5336–5339)",
        "see fids 5330, 5336-5339",
        "see fid 5330 and fids 5336-5339, 5344",
        "facts 5336-5339 cover it",
        "fid=5336-5339",
        "fids 5330-5350",                               # 20 wide: the limit
    ])
    def test_a_tight_range_in_a_fid_list_names_the_creates_inside_it(self, resp):
        problems, _ = _prose_check(resp, _rows(5337, 5338), [], [], [], [])
        assert problems == [], problems

    @pytest.mark.parametrize("resp", [
        "3 new papers (5336-5339)",                     # no fid token: a bare range may be anything
        "Greengard (2009, JCP 228:5336–5339)",          # a page range
        "artifacts 5336-5339 were rebuilt",             # "facts" inside another word
        "fid=5336 — 5339.12345 A paper title",          # an em dash separates a fid from what follows
        "fids 5336 - 5339",                             # a spaced hyphen is a dash too
        "fids 5339-5336",                               # not ascending
        "fids 5330-5351",                               # 21 wide: past the limit
        "37 dailies retired (fids 5300–5400)",          # too wide to be an enumeration
        "fids 5336-5339-01",                            # continues like a date
        "see fid 5330,\n5336-5339 bytes free",          # a list does not run on into the next line
    ])
    def test_other_ranges_do_not_name_what_lies_between(self, resp):
        problems, _ = _prose_check(resp, _rows(5337, 5338), [], [], [], [])
        assert problems == ["created 5337, 5338 not named in the response"], problems

    def test_a_range_with_short_ends_is_not_a_fid_range(self):
        problems, _ = _prose_check("Facts 1-20 below are grouped by topic.", _rows(12), [], [], [], [])
        assert problems == ["created 12 not named in the response"], problems

    @pytest.mark.parametrize("resp", [
        "token-pruning cluster (fids 4111-4113) already has a synthesis; wrote fid 5400",
        "Active entities: batch runs (fids 4111–4113), memory-verify (fid 4478). Wrote fid 5400.",
    ])
    def test_a_range_never_names_a_removed_id(self, resp):
        # A report names whole clusters as ranges; a duplicate deleted inside one and never named is the
        # hidden delete this check exists for (2026-12-08 review of the range rule's first version).
        problems, _ = _prose_check(resp, _rows(5400), [], [], _rows(4112), [])
        assert problems == ["removed 4112 not named in the response"], problems

    def test_a_range_is_still_no_claim(self):
        # the claim rules read no id out of a range, as before
        problems, _ = _prose_check("4 added (fids 5336-5339)", [], [], [], [], [])
        assert problems == [], problems

    def test_a_counted_participle_on_the_inventory_line_describes_the_window(self):
        # 2026-12-08 consolidate-synthesize: fids 1185, 1186 and 4079 had been updated the morning before
        # by another session and sat in the run's recent-window digest. The run wrote fid 5330 only.
        resp = ("**Step 1 — Inventory:** Recent 48h window: 6 papers (Li et al 2026, Yang et al. 2026), "
                "1 activity (fid 5323), 2 lessons updated (fid 1185, 1186), 1 researched fact updated "
                "(fid 4079), 2 project facts (fid 5014, 5015). Key entities: llama.cpp (12+ linked facts).\n\n"
                "**Step 4b — Cluster synthesis:** llama.cpp — fid=5330 | category=synthesis")
        problems, _ = _prose_check(resp, _rows(5330), [], [], [], [], job_name="consolidate-synthesize")
        assert problems == [], problems

    @pytest.mark.parametrize("line", [
        "**STEP 1 — Inventory (recent 48h):** 2 updated lessons (fid 1185, 1186)",
        "Inventory: 3 facts created (fids 1185, 1186, 4079), 1 paper",
        "- Step 1: Inventory: 12 project facts updated (fid 1185)",
        "**Step 1 — Inventory:** 2 lessons updated (fid 1185, 1186); **Step 2 — Orphans:** none",
    ])
    def test_inventory_line_variants_are_descriptions(self, line):
        problems, _ = _prose_check(line, [], [], [], [], [])
        assert problems == [], problems

    @pytest.mark.parametrize("resp", [
        "Recent 48h window: 2 lessons updated (fid 1185, 1186)",                  # no inventory label
        "Checked the inventory: 2 lessons updated (fid 1185, 1186)",               # the label does not open the line
        "> Inventory: 2 lessons updated (fid 1185, 1186)",                         # a quoted line
        "**Step 1 — Inventory:** removed fid 1185 and fid 1186 as noise",          # not a counted item
        "**Step 1 — Inventory:** fid 905 updated, fid 1185 and fid 1186",          # a fid is not a count
        "**Step 1 — Inventory:** 6 papers, 2 lessons updated, removed fid 1185 and fid 1186",  # a later verb
        "**Step 1 — Inventory:** 2 lessons I updated (fid 1185, 1186)",            # first person
        "**Step 1 — Inventory:** 2 lessons updated by me (fid 1185, 1186)",
        "**Step 1 — Inventory:** 2 new lessons added this run (fid 1185, 1186)",   # names this run
        "**Step 1 — Inventory:** 2 duplicates tonight merged (fid 1185, 1186)",
        "**Step 1 — Inventory:** 2 lessons added (fid 1185, 1186) this run",       # ... after the ids too
        "**Step 1 — Inventory:** 2 lessons added (fid 1185, 1186) tonight; 6 papers",
        "**Step 1 — Inventory updated this run:** 2 lessons updated (fid 1185, 1186)",
        "**Inventory cleanup:** 2 stale facts removed (fid 1185, 1186)",           # not the window's inventory
        "**Inventory (post-run):** 2 lessons added (fid 1185, 1186)",
        "**Inventory (recent, updated):** 2 lessons added (fid 1185, 1186)",       # a write in the window note
        "**Inventory (recent, this run):** 2 lessons added (fid 1185, 1186)",
        "**Step 5 — Inventory check:** 2 facts removed (fid 1185, 1186)",
        "**Step 1 — Inventory:**\n2 lessons updated (fid 1185, 1186)",             # only the labelled line
        "**Step 2 — Merges:** 2 lessons updated (fid 1185, 1186)",                 # another step's line
        "**STEP 1 — Inventory:** 6 papers. **STEP 4 — Dedup:** 2 duplicates removed (fid 1185, 1186).",
        "host/tools/cron-defects: 2 added (fids 1185, 1186)",                      # a job's own counted report
    ])
    def test_a_counted_write_elsewhere_stays_a_claim(self, resp):
        problems, _ = _prose_check(resp, [], [], [], [], [])
        assert len(problems) == 1, problems
        assert {1185, 1186} <= {int(n) for n in re.findall(r"\d+", problems[0].split(" but ")[0])}

@pytest.fixture(autouse=True)
def _clean_shared_registry():
    MemoryStore._shared.clear()
    yield
    for entry in list(MemoryStore._shared.values()):
        try:
            entry["conn"].close()
        except sqlite3.Error:
            pass
    MemoryStore._shared.clear()


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    return _fact_write_ledger


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "memory_store.db")
    yield s
    s.close()


class TestProseCheckInTheLedger:
    def test_ok_line_when_prose_matches(self, ledger, store):
        made = store.add_fact("LESSON: kept", category="lesson", source_session=SESSION)
        block = ledger(SESSION, response=f"Stored fid={made}.", job_name="testjob")
        assert "- **Prose check:** ok" in block

    def test_problem_line_names_the_hidden_delete(self, ledger, store):
        doomed = store.add_fact("OPEN QUESTION: prune me", category="open-question", source_session=OTHER)
        store.remove_fact(doomed, changed_by=SESSION)
        block = ledger(SESSION, response="Queue hygiene: nothing to prune tonight.", job_name="testjob")
        assert f"- **Prose check:** PROBLEM — removed {doomed} not named in the response" in block

    def test_phantom_claim_with_no_writes_at_all(self, ledger, store):
        block = ledger(SESSION, response="FACTS PROMOTED (2): fids 901, 902 stored.", job_name="dream-and-promote")
        assert "No fact-store writes recorded" in block
        assert "PROBLEM" in block and "901" in block

    def test_no_response_means_no_line(self, ledger, store):
        store.add_fact("LESSON: kept", category="lesson", source_session=SESSION)
        assert "Prose check" not in ledger(SESSION)
