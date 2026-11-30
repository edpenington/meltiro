"""Smoke tests for the extractor prompt builder.

The builders own one contract beyond what they each render: the text-only
render a session captures carries the exact strings the message carries. Both
sides are here, and so is the orchestrator call site that has to feed the
capture the message's own figure sequence for the contract to mean anything.
"""

import json
import re

import pytest

from meltiro.paper import load_paper
from meltiro.checker import CheckerConfig
from meltiro.config_bundle import load_config_bundle
from meltiro.errors import ConfigBundleError
from meltiro.orchestrator import Orchestrator
from meltiro.prompt_builder import (
    NO_EXHIBITS_NOTICE,
    build_initial_user_blocks,
    build_review_system_message,
    build_review_user_blocks,
    build_system_message,
    system_message_blocks,
)


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

CAPTIONS = {
    "table_01": "Table 1. Unit characteristics",
    "figure_01": "Figure 1. Study flow",
}



def test_system_message_includes_key_sections(synthetic_template,
                                               extractor_system_path):
    # The field catalogue lives in the tool input_schemas (each property's
    # description carries the field's description + allowed values), NOT in
    # the system message, which names no specific field at all. What the
    # system message DOES carry is: the workflow (with a GENERIC tool-call
    # budget and the interpolated per-field check budget) and the reference
    # list substituted for the {reference:gauge_list} placeholder.
    txt = build_system_message(
        system_prompt_path=extractor_system_path,
        max_checks_per_field=3,
        reference_lists={"gauge_list": [
            {"tool_name": "WDS-9"}, {"tool_name": "CRT-HD"}]},
    )
    # The tool-call budget is described generically, with NO number: the cap is
    # an operational bound, kept out of the prompt (and so out of prompt_hash
    # and config identity) so raising it on resume cannot change provenance.
    assert "tool-call budget" in txt
    assert "50 tool calls" not in txt
    # The per-field check budget is still interpolated (a genuine structure
    # signal), and it reads as a count of checks per field, not of rounds.
    assert "check budget for this run is 3" in txt
    # Whole word. The prompt legitimately says "surrounding text" and "the
    # ground on which", and a bare substring test reads both of those as the
    # check budget being described in rounds.
    assert re.search(r"\brounds?\b", txt, re.IGNORECASE) is None
    # Reference list rendered.
    assert "WDS-9" in txt
    assert "CRT-HD" in txt


def test_the_system_message_carries_nothing_of_the_paper(
        synthetic_template, extractor_system_path, review_system_path):
    # Both system messages are one string per config: the exhibits a study
    # supplies arrive labelled in the user message, so neither text varies
    # from paper to paper and both cache across a whole review.
    for build, path in ((build_system_message, extractor_system_path),
                        (build_review_system_message, review_system_path)):
        txt = build(system_prompt_path=path,
                    reference_lists={"gauge_list": []})
        for label in CAPTIONS:
            assert label not in txt


def test_each_attached_exhibit_is_labelled_with_its_caption():
    # A bare `table_01` says nothing about what the image holds, so the
    # bundle's declared caption follows the label in the block that introduces
    # the attachment. The label stays first and stays alone in the brackets,
    # because it is what an <img>label</img> citation carries.
    blocks = build_initial_user_blocks(
        "376", "Methods.",
        figures=[("table_01", PNG), ("figure_01", PNG)],
        image_captions=CAPTIONS,
    )
    texts = [b.get("text") for b in blocks if b["type"] == "text"]
    assert "[table_01] Table 1. Unit characteristics" in texts
    assert "[figure_01] Figure 1. Study flow" in texts


def test_the_reviewer_reads_the_same_labels_and_captions():
    blocks = build_review_user_blocks(
        "376", "Methods.", [("table_01", PNG)], {"study": {}},
        CAPTIONS,
    )
    texts = [b.get("text") for b in blocks if b["type"] == "text"]
    assert "[table_01] Table 1. Unit characteristics" in texts


def test_a_label_with_no_caption_arrives_bare():
    # An exhibits manifest that declares no caption for a crop, or a caller
    # with no caption map at all: the label arrives alone, with no trailing
    # space.
    for captions in (None, {"figure_01": "Figure 1. Study flow"}):
        blocks = build_initial_user_blocks(
            "376", "Methods.", figures=[("table_01", PNG)],
            image_captions=captions)
        texts = [b.get("text") for b in blocks if b["type"] == "text"]
        assert "[table_01]" in texts

    blocks = build_review_user_blocks(
        "376", "Methods.", [("table_01", PNG)], {"study": {}})
    texts = [b.get("text") for b in blocks if b["type"] == "text"]
    assert "[table_01]" in texts


def test_the_captured_user_prompt_mirrors_the_message(rendered_user_message):
    # `render_user_prompt_text` is what the session records as "the user
    # prompt", so its text blocks are the message's own, captions included.
    text = rendered_user_message(
        "376", "Methods.", ["table_01", "figure_01"], CAPTIONS)
    assert "[table_01] Table 1. Unit characteristics" in text
    assert "[figure_01] Figure 1. Study flow" in text


# A figure list that is neither alphabetical nor lower-cased, so a capture
# built from a sorted, normalised label set differs from the message in BOTH
# ways at once and either divergence fails the comparisons below.
MIXED_CASE_FIGURES = [("Table_02", PNG), ("figure_01", PNG), ("TABLE_01", PNG)]
MIXED_CASE_CAPTIONS = {
    "table_02": "Table 2. Removals by subgroup",
    "figure_01": "Figure 1. Study flow",
    "table_01": "Table 1. Unit characteristics",
}


def _capture_the_message_implies(blocks, labels):
    """The capture a message of `blocks` has to produce, built from `blocks`.

    The message's own text blocks in the message's own order, with the
    `(image: NAME)` stand-in written where each attachment's bytes are.
    Constructed rather than re-rendered, so a comparison against it is a
    comparison with the message and not with a second call of the function
    under test.
    """
    texts = [b["text"] for b in blocks if b["type"] == "text"]
    lead = len(texts) - len(labels)
    parts = texts[:lead]
    for label, text in zip(labels, texts[lead:]):
        parts += [text, f"(image: {label})"]
    return "\n\n".join(parts)


def test_the_capture_and_the_message_emit_the_same_strings(rendered_user_message):
    # The function's own contract: "the exact text strings match those
    # `build_initial_user_blocks` emits as text content blocks". A capture
    # built from the dispatcher's normalised label set would satisfy every
    # substring assertion above and still record `[table_01]` where the
    # message sent `[TABLE_01]`, in an order the message never used — so the
    # whole emitted text is compared, not membership of it.
    labels = [label for label, _ in MIXED_CASE_FIGURES]
    blocks = build_initial_user_blocks(
        "376", "Methods.", MIXED_CASE_FIGURES, MIXED_CASE_CAPTIONS)
    assert rendered_user_message(
        "376", "Methods.", labels, MIXED_CASE_CAPTIONS) == \
        _capture_the_message_implies(blocks, labels)


def _two_picture_package(tmp_path, make_package):
    """A package whose two pictures attach in an order their names do not
    sort in, so a capture built from the dispatcher's sorted set differs from
    the message."""
    body = (
        '<sec><title>Results</title><p>See Figure 1 and Table 1.</p>'
        '<fig id="zeta"><label>Figure 1</label><caption><p>Depot flow</p>'
        '</caption><graphic xlink:href="zeta.png"/></fig>'
        '<table-wrap id="alpha"><label>Table 1</label><caption><p>Depot '
        'readings</p></caption><graphic xlink:href="alpha.png"/>'
        '<table><thead><tr><th>Site</th><th>Mean</th></tr></thead><tbody>'
        '<tr><td>A</td><td>4.2</td></tr></tbody></table>'
        '<table-wrap-foot><fn><p>Readings are depot means over the round.'
        '</p></fn></table-wrap-foot></table-wrap></sec>')
    from conftest import PNG
    return make_package(tmp_path, "syn-two", body=body,
                        files={"zeta.png": PNG, "alpha.png": PNG + b"\0"})


def _orch_over(config_dir, paper_dir, out):
    return Orchestrator(
        load_config_bundle(config_dir), load_paper(paper_dir), out,
        extractor_model="claude-opus-4-8",
        checker_config=CheckerConfig(max_tokens=1024,
                                     checker_model="claude-sonnet-4-6"),
        review_model="claude-opus-4-8",
        extractor_max_tokens=4096, review_max_tokens=4096,
    )


def test_the_orchestrator_captures_the_prompt_it_sends(
        tmp_path, config_dir, make_package, stage_keys):
    paper_dir = _two_picture_package(tmp_path, make_package)
    orch = _orch_over(config_dir, paper_dir, tmp_path / "runs")
    orch.prepare_new_session()

    labels = list(load_paper(paper_dir).figure_bytes)
    captured = (orch.session.instrument_dir / "user_prompt.txt").read_text(
        encoding="utf-8")
    assert captured == _capture_the_message_implies(
        orch.messages[0]["content"], labels)
    assert labels == ["zeta", "alpha"]
    assert "[alpha] Table 1. Depot readings" in captured
    # The table's footnote and cells are in the text, once.
    assert captured.count("Readings are depot means over the round.") == 1
    assert "<td>4.2</td>" in captured


def test_system_message_blocks_carries_cache_control(synthetic_template,
                                                     extractor_system_path):
    txt = build_system_message(
        reference_lists={"gauge_list": []},
        system_prompt_path=extractor_system_path,
    )
    blocks = system_message_blocks(txt)
    assert len(blocks) == 1
    assert blocks[0]["type"] == "text"
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}


def test_unresolvable_reference_placeholder_fails_loudly(
        synthetic_template, extractor_system_path):
    # The shipped prompt cites {reference:gauge_list}; if the config bundle
    # does not provide that list, rendering must fail loudly rather than
    # ship a prompt with a dangling placeholder.
    with pytest.raises(ConfigBundleError) as excinfo:
        build_system_message(
            reference_lists={},
            system_prompt_path=extractor_system_path,
        )
    assert "gauge_list" in str(excinfo.value)


def test_initial_user_blocks_structure():
    blocks = build_initial_user_blocks(
        "376",
        "Methods. WDS-9 administered.",
        figures=[
            ("table_01", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16),
            ("figure_01", b"\x89PNG\r\n\x1a\n" + b"\x00" * 16),
        ],
    )
    # Header + paper text + (label + image) per figure.
    assert blocks[0]["type"] == "text"
    assert "study 376" in blocks[0]["text"]
    assert "#" not in blocks[0]["text"]  # neutral wording, no markdown heading
    assert "WDS-9 administered" in blocks[1]["text"]
    # Labels precede images.
    assert blocks[2]["type"] == "text" and "table_01" in blocks[2]["text"]
    assert blocks[3]["type"] == "image"
    assert blocks[4]["type"] == "text" and "figure_01" in blocks[4]["text"]
    assert blocks[5]["type"] == "image"
    # Last block carries cache_control.
    assert blocks[-1].get("cache_control") == {"type": "ephemeral"}


def test_initial_user_blocks_no_figures():
    blocks = build_initial_user_blocks(
        "376", "Methods. WDS-9 administered.", figures=[],
    )
    # Header + paper text + the statement that none accompany the study.
    assert len(blocks) == 3
    assert blocks[-1]["text"] == NO_EXHIBITS_NOTICE
    assert blocks[-1].get("cache_control") == {"type": "ephemeral"}


# ---------------------------------------------------------------------------
# What the message says when nothing is attached
# ---------------------------------------------------------------------------

class TestTheMessageStatesWhenNoExhibitsAccompanyTheStudy:
    """Exhibit presence is the message's fact to state, on both stages.

    A system prompt is one string per config, so it cannot know whether this
    study ships crops or whether this role's model can accept one. The message
    can: it carries the labelled attachments, or it carries the statement that
    there are none. Neither role is left inferring the absence from a message
    that simply stops after the paper text.
    """

    def test_the_extractors_message_carries_it(self):
        blocks = build_initial_user_blocks("376", "Methods.", figures=[])
        assert NO_EXHIBITS_NOTICE in [
            b.get("text") for b in blocks if b["type"] == "text"]

    def test_the_reviewers_message_carries_it(self):
        blocks = build_review_user_blocks(
            "376", "Methods.", [], {"study": {}}, CAPTIONS)
        assert NO_EXHIBITS_NOTICE in [
            b.get("text") for b in blocks if b["type"] == "text"]

    def test_the_captured_prompt_mirrors_it(self, rendered_user_message):
        # `render_user_prompt_text` is the session's record of the message, so
        # the statement has to be in the record exactly as it is on the wire.
        text = rendered_user_message("376", "Methods.", [], CAPTIONS)
        assert NO_EXHIBITS_NOTICE in text

    @pytest.mark.parametrize("build,extra", [
        (build_initial_user_blocks, ()),
        (build_review_user_blocks, ({"study": {}},)),
    ], ids=["extractor", "reviewer"])
    def test_a_message_that_does_carry_exhibits_does_not(self, build, extra):
        # The other half of the pair: the statement is the empty case's, not a
        # standing preamble, so a study with a crop reads its label instead.
        blocks = build("376", "Methods.", [("table_01", PNG)], *extra,
                       CAPTIONS)
        texts = [b.get("text") for b in blocks if b["type"] == "text"]
        assert NO_EXHIBITS_NOTICE not in texts
        assert "[table_01] Table 1. Unit characteristics" in texts


def _section_text(haystack, heading):
    """Pull out the text under a `## heading` for assertion purposes."""
    needle = "## " + heading
    if needle not in haystack:
        return ""
    after = haystack.split(needle, 1)[1]
    # Stop at next `## ` heading.
    return after.split("\n## ", 1)[0]


def test_a_resumed_session_rebuilds_the_message_it_paused_on(
        tmp_path, config_dir, make_package, stage_keys):
    """The resume path builds the initial message a second time, and the
    conversation it rebuilds is prepended to every replayed turn."""
    paper_dir = _two_picture_package(tmp_path, make_package)
    out = tmp_path / "runs"
    first = _orch_over(config_dir, paper_dir, out)
    first.prepare_new_session()

    resumed = _orch_over(config_dir, paper_dir, out)
    resumed.resume_session(first.session.session_dir)
    assert resumed.messages[0]["content"] == first.initial_user_blocks


def test_the_reviewer_is_shown_the_pictures_the_extractor_was(
        tmp_path, config_dir, make_package, stage_keys, monkeypatch,
        attached_crops):
    from meltiro import orchestrator as orch_mod

    paper_dir = _two_picture_package(tmp_path, make_package)
    orch = _orch_over(config_dir, paper_dir, tmp_path / "runs")
    orch.prepare_new_session()

    built = {}
    real = orch_mod.build_review_user_blocks

    def _spy(*args, **kwargs):
        blocks = real(*args, **kwargs)
        built["blocks"] = blocks
        return blocks

    monkeypatch.setattr(orch_mod, "build_review_user_blocks", _spy)
    monkeypatch.setattr(orch_mod, "get_tool_definitions",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError))
    orch._adapter_for_role = lambda role: object()
    with pytest.raises(RuntimeError):
        orch._final_review()

    assert attached_crops(built["blocks"]) == attached_crops(
        orch.initial_user_blocks)


def test_the_session_records_the_pictures_the_message_carried(
        tmp_path, config_dir, make_package, stage_keys):
    paper_dir = _two_picture_package(tmp_path, make_package)
    orch = _orch_over(config_dir, paper_dir, tmp_path / "runs")
    orch.prepare_new_session()

    recorded = json.loads(
        (orch.session.instrument_dir / "image_labels.json").read_text(
            encoding="utf-8"))
    assert recorded == [
        {"label": "zeta", "document": None, "caption": "Figure 1. Depot flow"},
        {"label": "alpha", "document": None,
         "caption": "Table 1. Depot readings"},
    ]


def test_a_jpeg_is_sent_as_a_jpeg():
    from meltiro.prompt_builder import image_block

    jpeg = b"\xff\xd8\xff\xe0" + b"\0" * 16
    assert image_block(jpeg)["source"]["media_type"] == "image/jpeg"
    assert image_block(PNG)["source"]["media_type"] == "image/png"
