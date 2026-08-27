"""Tests for the per-field checker prompt assembly."""

from meltiro.checker_prompts import (
    build_checker_system_text,
    build_checker_user_message,
    build_record_context,
    system_message_blocks,
)


def _spec_from_template(template, block_key, variable):
    from meltiro.template import iter_fields
    for f in iter_fields(template[block_key]):
        if f["variable"] == variable:
            return f
    raise KeyError(variable)


class TestSystemText:
    def test_describes_verdict_vocabulary(self, synthetic_template,
                                          checker_system_path):
        # Field-specific text lives in the per-field user message, NOT the
        # system prompt. The system prompt is generic: it describes the
        # checker's role, the inputs it receives, and the verdict
        # vocabulary.
        txt = build_checker_system_text(
            system_prompt_path=checker_system_path,
            max_checks_per_field=2,
            reference_lists={"gauge_list": []})
        assert "verdict" in txt.lower()
        assert "ok" in txt and "challenge" in txt
        assert "evidence" in txt.lower()

    def test_no_field_catalogue_bloat(self, synthetic_template,
                                      checker_system_path):
        # A field catalogue in the system prompt would bloat cached tokens
        # with information the checker never needs (sibling fields, fields
        # outside the one under review). Its absence is asserted
        # explicitly, so putting it back has to be a deliberate act.
        txt = build_checker_system_text(
            system_prompt_path=checker_system_path,
            max_checks_per_field=2,
            reference_lists={"gauge_list": []})
        assert "primary_aim" not in txt
        assert "outcome_category" not in txt

    def test_cache_control_wrapper(self, synthetic_template,
                                   checker_system_path):
        txt = build_checker_system_text(
            system_prompt_path=checker_system_path,
            max_checks_per_field=2,
            reference_lists={"gauge_list": []})
        blocks = system_message_blocks(txt)
        assert blocks[0]["cache_control"] == {"type": "ephemeral"}


# A representative context-field order, in the shape a config declares under
# records.<entity>.checker_context_fields. The engine reads the order from the
# template (build_record_context takes it as an argument) and NEVER from a
# constant, so this list is the tests' own.
_CONTEXT_VARS = [
    "gauge", "gauge_score_format", "outcome_variable", "outcome_category",
    "statistical_method", "effect_type", "subgroup",
]


class TestRecordContext:
    def test_leads_with_record_id(self):
        rel = {"record_id": "relationship_3", "gauge": {"value": "WDS-9"}}
        ctx = build_record_context(rel, _CONTEXT_VARS)
        # The engine record id is the identifier, and it leads the label.
        assert ctx.startswith("relationship_3")
        assert "relationship_3 —" in ctx
        assert "WDS-9" in ctx

    def test_full_context(self):
        rel = {
            "record_id": "relationship_1",
            "gauge": {"value": "WDS-9"},
            "gauge_score_format": {"value": "Total score"},
            "outcome_variable": {"value": "Unplanned removal"},
            "outcome_category": {"value": "Failure state"},
            "statistical_method": {"value": "Logistic regression"},
            "effect_type": {"value": "OR"},
            "subgroup": {"value": "Load-bearing brackets only"},
        }
        ctx = build_record_context(rel, _CONTEXT_VARS)
        assert "WDS-9" in ctx
        assert "Unplanned removal" in ctx
        assert "Load-bearing brackets only" in ctx
        # Order: gauge first, subgroup last.
        assert ctx.index("WDS-9") < ctx.index("Unplanned removal")
        assert (ctx.index("Unplanned removal")
                < ctx.index("Load-bearing brackets only"))

    def test_order_follows_the_supplied_list(self):
        # The order is the template's, not any fixed order: reverse the list
        # and the context reads back-to-front.
        rel = {
            "record_id": "relationship_1",
            "gauge": {"value": "WDS-9"},
            "subgroup": {"value": "Load-bearing brackets only"},
        }
        ctx = build_record_context(rel, list(reversed(_CONTEXT_VARS)))
        assert ctx.index("Load-bearing brackets only") < ctx.index("WDS-9")

    def test_fields_outside_the_context_list_are_ignored(self):
        rel = {
            "record_id": "relationship_1",
            "gauge": {"value": "WDS-9"},
            "effect_size": {"value": "1.34"},  # not a context field
        }
        ctx = build_record_context(rel, _CONTEXT_VARS)
        assert "WDS-9" in ctx
        assert "1.34" not in ctx

    def test_missing_components_skipped(self):
        rel = {
            "record_id": "relationship_1",
            "gauge": {"value": "WDS-9"},
            "outcome_variable": {"value": "DI-4"},
            # other context fields missing entirely
        }
        ctx = build_record_context(rel, _CONTEXT_VARS)
        assert "WDS-9" in ctx
        assert "DI-4" in ctx
        # No empty pipes between dropped fields.
        assert "| |" not in ctx

    def test_all_null_falls_back_to_bare_record_id(self):
        rel = {"record_id": "relationship_7"}
        ctx = build_record_context(rel, _CONTEXT_VARS)
        # No populated context fields: the bare record id, no separator.
        assert ctx == "relationship_7"

    def test_empty_context_list_is_bare_record_id(self):
        rel = {"record_id": "relationship_2", "gauge": {"value": "WDS-9"}}
        ctx = build_record_context(rel, [])
        assert ctx == "relationship_2"

    def test_a_context_value_that_spans_lines_is_still_one_line(self):
        # The label goes on a line of the checker's prompt that says which
        # record is under review, and a context field's value is a model's
        # string. A break in it would put the rest of the record's identity on
        # a line of its own, where it reads as something the engine wrote.
        rel = {"record_id": "relationship_4",
               "gauge": {"value": "Total\nscore"},
               "outcome_variable": {"value": "Unplanned\r\n  removal   rate"}}
        ctx = build_record_context(rel, ["gauge", "outcome_variable"])
        assert ctx == (
            "relationship_4 — Total score | Unplanned removal rate")
        assert ctx.splitlines() == [ctx]


class TestUserMessage:
    def test_study_field_text_sourced(self, synthetic_template,
                                      checker_partials_dir):
        spec = _spec_from_template(
            synthetic_template, "study_fields", "primary_aim")
        envelope = {
            "value": "Assess WDS-9 in brackets under load",
            "evidence": "<q>WDS-9 was administered to 348 units</q>",
        }
        blocks = build_checker_user_message(
            field_path="study.primary_aim",
            field_spec=spec,
            envelope=envelope,
            identity_context=(
                "Abstract: A study of WDS-9 in brackets under load."),
            image_labels=set(),
            partials_dir=checker_partials_dir,
        )
        assert len(blocks) == 1
        text = blocks[0]["text"]
        assert "primary_aim" in text
        assert "A study of WDS-9 in brackets under load." in text
        assert "WDS-9 was administered" in text
        assert "Assess WDS-9 in brackets under load" in text

    def test_relationship_field_with_record_context(self, synthetic_template,
                                                     checker_partials_dir):
        spec = _spec_from_template(
            synthetic_template, "record_fields", "effect_size")
        envelope = {
            "value": "1.34",
            "evidence": "<q>odds ratio for unplanned removal was 1.34</q>",
        }
        blocks = build_checker_user_message(
            field_path="record.relationship_1.effect_size",
            field_spec=spec,
            envelope=envelope,
            identity_context="WDS-9 | Unplanned removal | Failure state",
            image_labels=set(),
            partials_dir=checker_partials_dir,
        )
        text = blocks[0]["text"]
        assert "WDS-9 | Unplanned removal | Failure state" in text
        assert "1.34" in text

    def test_multi_quote_evidence(self, synthetic_template,
                                  checker_partials_dir):
        spec = _spec_from_template(
            synthetic_template, "study_fields", "primary_aim")
        envelope = {
            "value": "X",
            "evidence": (
                "<q>first quote</q> <q>second quote</q> <q>third quote</q>"
            ),
        }
        blocks = build_checker_user_message(
            field_path="study.primary_aim",
            field_spec=spec,
            envelope=envelope,
            identity_context="ctx",
            image_labels=set(),
            partials_dir=checker_partials_dir,
        )
        text = blocks[0]["text"]
        assert "first quote" in text
        assert "second quote" in text
        assert "third quote" in text

    def test_image_sourced_attaches_image(self, synthetic_template,
                                          checker_partials_dir):
        # The crop as the bundle read it, passed in the map a run holds.
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

        spec = _spec_from_template(
            synthetic_template, "record_fields", "effect_size")
        envelope = {
            "value": "1.34",
            "evidence": "<img>table_02</img>",
        }
        blocks = build_checker_user_message(
            field_path="record.relationship_1.effect_size",
            field_spec=spec,
            envelope=envelope,
            identity_context="WDS-9 | Unplanned removal",
            image_labels={"table_02"},
            partials_dir=checker_partials_dir,
            figures={"table_02": png_bytes},
        )
        # Two prefixed blocks (label + image) before the text.
        assert any(b.get("type") == "image" for b in blocks)
        # Text block describes the image situation.
        text = next(b["text"] for b in blocks if b.get("type") == "text"
                    and "Field under review" in b["text"])
        assert "table_02" in text
        assert "treat it AS the evidence" in text

    def test_a_recheck_sees_a_genuinely_fresh_context(
            self, synthetic_template, checker_partials_dir):
        # A field checked a second time after a revision is checked from
        # scratch: nothing about the earlier check reaches the new message,
        # so the checker judges the new value on its own merits rather than
        # re-arguing with itself. The message is a function of the envelope
        # alone, and there is no slot for anything else.
        spec = _spec_from_template(
            synthetic_template, "study_fields", "primary_aim")
        blocks = build_checker_user_message(
            field_path="study.primary_aim",
            field_spec=spec,
            envelope={"value": "X", "evidence": "<q>quote</q>", "notes": None},
            identity_context="ctx",
            image_labels=set(),
            partials_dir=checker_partials_dir,
        )
        text = blocks[0]["text"]
        for absent in ("Prior", "prior", "round", "challenge", "previous",
                       "Re-evaluate", "rebuttal"):
            assert absent not in text


class TestFieldNoteBlock:
    """The `{notes_block}` slot: the checker DOES see the field's own note.

    A field note is the written-down reasoning a human preparing an extraction
    for checking would hand over with the value, so withholding it would leave
    the checker judging a value whose stated grounds it cannot see. The scope
    notes (study, record) are a different thing and never reach the checker;
    see test_checker_notes_filter.py.
    """

    def _text(self, template, path, envelope, **kwargs):
        blocks = build_checker_user_message(
            field_path="study.primary_aim",
            field_spec=_spec_from_template(template, "study_fields",
                                           "primary_aim"),
            envelope=envelope,
            identity_context="ctx",
            image_labels=set(),
            partials_dir=path,
            **kwargs,
        )
        return blocks[0]["text"]

    def test_a_note_is_rendered_under_its_own_heading(
            self, synthetic_template, checker_partials_dir):
        text = self._text(synthetic_template, checker_partials_dir, {
            "value": "X",
            "evidence": "<q>quote</q>",
            "notes": "read off the third column of table 2",
        })
        assert "Extractor's note on this field" in text
        assert "read off the third column of table 2" in text
        # Framed as commentary, so the checker does not read it as evidence.
        assert "not evidence" in text

    def test_no_note_leaves_no_trace(self, synthetic_template,
                                     checker_partials_dir):
        text = self._text(synthetic_template, checker_partials_dir, {
            "value": "X", "evidence": "<q>quote</q>", "notes": None,
        })
        assert "Extractor's note" not in text
        assert "{notes_block}" not in text

    def test_an_absent_notes_key_leaves_no_trace(
            self, synthetic_template, checker_partials_dir):
        text = self._text(synthetic_template, checker_partials_dir, {
            "value": "X", "evidence": "<q>quote</q>",
        })
        assert "Extractor's note" not in text
        assert "{notes_block}" not in text

    def test_a_whitespace_only_note_is_no_note(
            self, synthetic_template, checker_partials_dir):
        text = self._text(synthetic_template, checker_partials_dir, {
            "value": "X", "evidence": "<q>quote</q>", "notes": "   \n  ",
        })
        assert "Extractor's note" not in text

    def test_the_empty_branch_leaves_the_message_ending_at_the_value(
            self, synthetic_template, checker_partials_dir):
        # The shipped template puts the slot on its own line and it is the last
        # line, so a field with no note produces a message that simply ends at
        # the value, with no empty heading trailing it.
        text = self._text(
            synthetic_template, checker_partials_dir,
            {"value": "X", "evidence": "<q>quote</q>", "notes": None})
        assert text.endswith('## Value claimed by the extractor\n\n"X"\n')

    def test_evidence_prose_is_still_withheld(
            self, synthetic_template, checker_partials_dir):
        # The note is the sanctioned channel for reasoning. Prose smuggled
        # inside the evidence string stays withheld, so the two rules do not
        # contradict: reasoning reaches the checker via the note or not at all.
        text = self._text(synthetic_template, checker_partials_dir, {
            "value": "X",
            "evidence": "<q>quote</q> this prose is my own argument",
            "notes": None,
        })
        assert "this prose is my own argument" not in text


# ---------------------------------------------------------------------------
# One rule for a label, one spelling in the message
# ---------------------------------------------------------------------------

class TestTheLabelACitationSpells:
    """The checker resolves a citation the way every other consumer does.

    A model writes a label as it reads it, so `Table_01`, `TABLE_01` and a
    spaced `<img> table_01 </img>` are one citation. `bundle.normalise_label`
    is what a label MEANS here, and the attach lookup goes through it on both
    sides: a comparison of its own would resolve a citation the dispatcher had
    already admitted to no crop at all, and the checker would then be told an
    image is attached that the message does not carry.

    What the message PRINTS is the spelling the evidence used, because two
    spellings of one label in one message read as two exhibits.
    """

    EVIDENCE_SPELLINGS = ["Table_01", "TABLE_01", "table_01",
                          " Table_01 ", "\ttable_01\n"]

    def _orch(self, config_dir, bundle_dir, out_dir):
        from meltiro.bundle import load_bundle
        from meltiro.checker import CheckerConfig
        from meltiro.config_bundle import load_config_bundle
        from meltiro.orchestrator import Orchestrator

        orch = Orchestrator(
            load_config_bundle(config_dir), load_bundle(bundle_dir), out_dir,
            extractor_model="claude-opus-4-8",
            checker_config=CheckerConfig(max_tokens=1024,
                                         checker_model="claude-sonnet-4-6",
                                         context_chars=0),
            review_model=None, final_review=False,
            max_checks_per_field=2,
            extractor_max_tokens=4096,
        )
        orch.prepare_new_session()
        return orch

    def _checker_blocks(self, config_dir, bundle_dir, out_dir, evidence):
        from meltiro.extraction_record import ExtractionRecord

        orch = self._orch(config_dir, bundle_dir, out_dir)
        record = ExtractionRecord()
        record.apply_update_study(study={
            "sample_size": {"value": 402,
                            "evidence": f"<img>{evidence}</img>"}})
        orch.extraction_record = record
        calls, _ = orch._build_checker_calls(["study.sample_size"])
        return calls[0]["user_message_blocks"]

    def test_every_spelling_of_one_label_attaches_the_crop(
            self, config_dir, mixed_case_paper, tmp_path, stage_keys,
            attached_crops):
        crop = (mixed_case_paper / "figures" / "Table_01.png").read_bytes()
        for index, evidence in enumerate(self.EVIDENCE_SPELLINGS):
            blocks = self._checker_blocks(
                config_dir, mixed_case_paper, tmp_path / f"runs-{index}",
                evidence)
            assert [png for _, png in attached_crops(blocks)] == [crop], \
                evidence

    def test_the_label_block_spells_it_as_the_evidence_line_does(
            self, config_dir, mixed_case_paper, tmp_path, stage_keys,
            attached_crops):
        # One label, one spelling in one message: the evidence line names the
        # label the extractor wrote, and the block above the crop names the
        # same string or a reader sees two exhibits.
        blocks = self._checker_blocks(
            config_dir, mixed_case_paper, tmp_path / "runs", "TABLE_01")
        assert [label for label, _ in attached_crops(blocks)] == ["TABLE_01"]
        body = next(b["text"] for b in blocks if b.get("type") == "text"
                    and "Field under review" in b["text"])
        assert "`TABLE_01`" in body

    def test_an_unknown_label_is_neither_announced_nor_attached(
            self, synthetic_template, checker_partials_dir):
        # The dispatcher refuses an unknown label before a check is built, so
        # this guard is the only one at this layer — and without it the
        # checker is told an image is attached that the message does not
        # carry, which is the one thing it cannot check its way out of.
        spec = _spec_from_template(
            synthetic_template, "record_fields", "effect_size")
        blocks = build_checker_user_message(
            field_path="record.relationship_1.effect_size",
            field_spec=spec,
            envelope={"value": "1.34", "evidence": "<img>table_99</img>"},
            identity_context="WDS-9 | Unplanned removal",
            image_labels={"table_02"},
            partials_dir=checker_partials_dir,
            figures={"table_02": b"\x89PNG\r\n\x1a\n"},
        )
        assert not any(b.get("type") == "image" for b in blocks)
        text = "\n".join(b["text"] for b in blocks if b.get("type") == "text")
        assert "attached" not in text
        assert "table_99" not in text


class TestTheCheckerIsToldWhereItsCropIs:
    """"Above" is a fact about the message, so the message settles it.

    The image blocks are prepended, so a crop arrives BEFORE the text asking
    about it — deliberately, so the checker reads the question after the image
    it is about. A block saying "attached below" sends a model looking past
    the end of its own message for evidence it was handed first, and the two
    halves can be edited apart because neither mentions the other.

    Both forms are here: one citation and several.
    """

    def _blocks(self, template, partials_dir, evidence, figures):
        spec = _spec_from_template(template, "record_fields", "effect_size")
        return build_checker_user_message(
            field_path="record.relationship_1.effect_size",
            field_spec=spec,
            envelope={"value": "1.34", "evidence": evidence},
            identity_context="WDS-9 | Unplanned removal",
            image_labels=set(figures),
            partials_dir=partials_dir,
            figures=figures,
        )

    def _positions(self, blocks):
        first_image = next(i for i, b in enumerate(blocks)
                           if b.get("type") == "image")
        question = next(i for i, b in enumerate(blocks)
                        if b.get("type") == "text"
                        and "Field under review" in b["text"])
        return first_image, question, blocks[question]["text"]

    def test_one_citation(self, synthetic_template, checker_partials_dir):
        blocks = self._blocks(
            synthetic_template, checker_partials_dir,
            "<img>table_02</img>", {"table_02": b"\x89PNG\r\n\x1a\n"})
        first_image, question, text = self._positions(blocks)
        assert first_image < question
        assert "the cropped image is attached above" in text
        assert "attached below" not in text

    def test_several_citations(self, synthetic_template,
                               checker_partials_dir):
        blocks = self._blocks(
            synthetic_template, checker_partials_dir,
            "<img>table_02</img> and <img>figure_03</img>",
            {"table_02": b"\x89PNG\r\n\x1a\n",
             "figure_03": b"\x89PNG\r\n\x1a\nx"})
        first_image, question, text = self._positions(blocks)
        assert first_image < question
        assert sum(1 for b in blocks if b.get("type") == "image") == 2
        assert "cropped images attached above" in text
        assert "attached below" not in text
