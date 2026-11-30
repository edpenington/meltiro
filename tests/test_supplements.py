"""Supplementary material reaches a run as a document of its own.

alteksto declares every supplement in `package.json`, converts a PDF one into
a document of its own, and renders it with its exhibits' names prefixed
`supN-`. A run shows each in a delimited section after the article, says so
in place when one was not converted, cites its pictures by name like the
article's, and checks a quote against its text as well as the article's.
"""

import pytest

from meltiro import framing
from meltiro.config_bundle import load_config_bundle
from meltiro.fingerprint import paper_fingerprint
from meltiro.orchestrator import Orchestrator
from meltiro.checker import CheckerConfig
from meltiro.paper import load_paper
from meltiro.prompt_builder import (
    NO_ARTICLE_EXHIBITS_NOTICE,
    NO_SUPPLEMENT_CONTENT_NOTICE,
    NO_SUPPLEMENT_EXHIBITS_NOTICE,
    NO_SUPPLEMENT_TEXT_NOTICE,
    build_initial_user_blocks,
    supplement_blocks,
)
from meltiro.quote_check import locate_quote, validate_evidence


SUPPLEMENT_WORDS = "Turnaround is given per shift rather than pooled"


def _texts(blocks):
    return [b["text"] for b in blocks if b.get("type") == "text"]


@pytest.fixture
def supplemented(paper_supplemented_dir):
    return load_paper(paper_supplemented_dir)


def _orch(config_dir, paper_dir, out_dir, *, checker=True):
    return Orchestrator(
        load_config_bundle(config_dir), load_paper(paper_dir), out_dir,
        extractor_model="claude-opus-4-8",
        checker_config=CheckerConfig(max_tokens=1024,
                                     checker_model="claude-sonnet-4-6",
                                     context_chars=200),
        review_model="claude-opus-4-8",
        max_checks_per_field=2 if checker else 0,
        extractor_max_tokens=4096, review_max_tokens=4096,
    )


class TestTheLoaderCarriesThem:
    def test_every_declared_supplement_in_declared_order(self, supplemented):
        assert list(supplemented.supplements) == ["sup1", "sup2"]

    def test_a_converted_one_carries_its_text_and_pictures(
            self, supplemented):
        s = supplemented.supplements["sup1"]
        assert s.converted and s.reason is None
        assert s.title.startswith("Supplement A. Turnaround time by shift")
        assert SUPPLEMENT_WORDS in s.text
        assert list(s.figure_bytes) == ["sup1-table_s1"]
        assert s.exhibits["sup1-table_s1"].startswith("Table S1. ")
        assert "<table>" in s.table_html["sup1-table_s1"]

    def test_one_not_converted_says_why(self, supplemented):
        s = supplemented.supplements["sup2"]
        assert not s.converted
        assert s.reason == "data format, not a document"
        assert s.source == "supplement_b.xlsx"
        assert s.text is None and s.figure_bytes == {}

    def test_its_pictures_are_citable_like_the_articles(self, supplemented):
        assert supplemented.citable_labels() == {"table_01", "sup1-table_s1"}

    def test_a_supplement_with_no_printed_title_is_named_by_its_file(
            self, tmp_path, make_package):
        d = make_package(
            tmp_path, "syn-untitled",
            body='<p>Words.</p><supplementary-material id="s1" '
                 'xlink:href="s1.xlsx"/>',
            supplements=[{"converts": "s1.xlsx", "title": None,
                          "reason": "data format, not a document"}])
        assert load_paper(d).supplements["sup1"].title == "s1.xlsx"


class TestAQuoteFromASupplementIsChecked:
    def test_it_is_in_the_text_a_quote_is_checked_against(
            self, supplemented):
        assert SUPPLEMENT_WORDS not in supplemented.text
        assert locate_quote(SUPPLEMENT_WORDS, supplemented.quote_text)

    def test_a_cell_of_a_supplements_table_is_quotable(self, supplemented):
        assert validate_evidence(
            "<q>5.2 (3.9-6.8)</q>", supplemented.quote_text,
            supplemented.citable_labels(), "5.2", "study.x") == []

    def test_the_checkers_window_names_the_document(self, supplemented):
        from meltiro.checker_prompts import _render_evidence_block

        rendered, _ = _render_evidence_block(
            f"<q>{SUPPLEMENT_WORDS}</q>", set(),
            paper_text=supplemented.quote_text, context_chars=120)
        assert "--- SUPPLEMENT sup1: Supplement A." in rendered

    def test_an_articles_window_names_no_supplement(self, supplemented):
        from meltiro.checker_prompts import _render_evidence_block

        rendered, _ = _render_evidence_block(
            "<q>Turnaround improved on every measure</q>", set(),
            paper_text=supplemented.quote_text, context_chars=120)
        assert "--- SUPPLEMENT" not in rendered


class TestItReachesTheMessageAsItsOwnDocument:
    def test_each_supplement_has_a_delimited_section_after_the_article(
            self, config_dir, paper_supplemented_dir, tmp_path):
        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        blocks, attached = orch._extractor_message()
        texts = _texts(blocks)
        joined = "\n".join(texts)
        opens = [framing.supplement_open(s["name"], s["title"])
                 for s in orch.supplements]
        assert all(line in texts for line in opens)
        assert joined.index(framing.PAPER_TEXT_CLOSE) < joined.index(opens[0])
        assert joined.index(opens[0]) < joined.index(opens[1])
        assert SUPPLEMENT_WORDS in joined.split(opens[0])[1].split(
            framing.supplement_close("sup1"))[0]
        # The supplement's picture is attached inside its own section.
        assert attached == [("table_01", None), ("sup1-table_s1", "sup1")]
        assert "[sup1-table_s1] Table S1. Median turnaround time by shift, " \
            "site and rota period" in texts

    def test_an_unconverted_supplement_is_named_and_said_to_be_absent(
            self, supplemented, config_dir, paper_supplemented_dir, tmp_path):
        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        section = "\n".join(_texts(orch._extractor_message()[0])).split(
            framing.supplement_open("sup2", supplemented.supplements[
                "sup2"].title))[1]
        assert ("(this supplement is the file supplement_b.xlsx, which was "
                "not converted: data format, not a document. Its content is "
                "not shown here.)") in section

    def test_the_reviewer_is_shown_the_same_sections(
            self, config_dir, paper_supplemented_dir, tmp_path):
        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        review = "\n".join(_texts(orch._review_message("{}")[0]))
        extractor = "\n".join(_texts(orch._extractor_message()[0]))
        for s in orch.supplements:
            line = framing.supplement_open(s["name"], s["title"])
            assert line in review and line in extractor

    def test_the_session_records_the_document_of_each_picture(
            self, config_dir, paper_supplemented_dir, tmp_path):
        import json

        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        orch.prepare_new_session()
        recorded = json.loads((orch.session.instrument_dir /
                               "image_labels.json").read_text())
        assert [(e["label"], e["document"]) for e in recorded] == [
            ("table_01", None), ("sup1-table_s1", "sup1")]
        assert set(orch.session.meta["image_hashes"]) == {
            "table_01", "sup1-table_s1"}

    def test_the_dry_run_manifest_names_the_document(
            self, config_dir, paper_supplemented_dir, tmp_path, capsys):
        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        orch.dry_run_report(tmp_path / "report")
        capsys.readouterr()
        manifest = (tmp_path / "report" / "attached_exhibits.txt").read_text()
        assert [line.strip() for line in manifest.splitlines()
                if line.strip()] == ["[table_01]", "(sup1) [sup1-table_s1]"]


class TestTheCheckerIsHandedASupplementsPicture:
    def test_with_its_footnote_and_table(
            self, config_dir, paper_supplemented_dir, tmp_path):
        from meltiro.extraction_record import ExtractionRecord

        orch = _orch(config_dir, paper_supplemented_dir, tmp_path / "runs")
        orch.prepare_new_session()
        record = ExtractionRecord()
        record.apply_update_study(study={"sample_size": {
            "value": 402, "evidence": "<img>sup1-table_s1</img>"}})
        orch.extraction_record = record
        calls, _ = orch._build_checker_calls(["study.sample_size"])
        blocks = calls[0]["user_message_blocks"]
        assert sum(b.get("type") == "image" for b in blocks) == 1
        label = next(t for t in _texts(blocks)
                     if t.startswith("[sup1-table_s1]"))
        assert "Footnote: IQR, interquartile range." in label
        assert "<td>Night</td>" in label


class TestEverySectionStateSaysWhatItHolds:
    @pytest.mark.parametrize("text,figures,notice", [
        ("Prose.", [], NO_SUPPLEMENT_EXHIBITS_NOTICE),
        (None, [("sup1-t1", b"\x89PNG")], NO_SUPPLEMENT_TEXT_NOTICE),
        (None, [], NO_SUPPLEMENT_CONTENT_NOTICE),
    ])
    def test_the_notice(self, text, figures, notice):
        blocks = supplement_blocks({"name": "sup1", "title": "S", "text": text,
                                    "figures": figures})
        assert notice in _texts(blocks)

    def test_a_paper_whose_pictures_are_all_supplementary_says_so(self):
        blocks = build_initial_user_blocks(
            "s", "The paper.", [], supplements=[
                {"name": "sup1", "title": "S", "text": None,
                 "figures": [("sup1-t1", b"\x89PNG")]}])
        assert NO_ARTICLE_EXHIBITS_NOTICE in _texts(blocks)


class TestThePapersIdentity:
    def test_a_supplement_landing_moves_no_article_axis(
            self, tmp_path, paper_supplemented_dir, copy_package,
            edit_article):
        before = paper_fingerprint(load_paper(paper_supplemented_dir))
        after_dir = copy_package(paper_supplemented_dir, tmp_path)
        edit_article(after_dir, SUPPLEMENT_WORDS,
                     "Turnaround is reported per shift rather than pooled",
                     document="supplements/supplement-1/supplement-1.xml")
        after = paper_fingerprint(load_paper(after_dir))
        assert after["supplements_fp"] != before["supplements_fp"]
        for axis in ("text_fp", "figures_fp", "sidecar_fp"):
            assert after[axis] == before[axis], axis


class TestEveryRoleShownASectionIsBriefedOnIt:
    @pytest.mark.parametrize("name", ["extractor", "reviewer"])
    def test_the_briefing_describes_the_section_and_its_names(self, name):
        from importlib.resources import files

        text = files("meltiro").joinpath(
            f"engine_prompts/{name}.md").read_text(encoding="utf-8")
        assert "--- SUPPLEMENT <name>: <title> ---" in text
        assert "not converted" in text
        assert "`sup1-tab1`" in text

    def test_the_checker_is_told_a_quote_may_come_from_a_supplement(self):
        from importlib.resources import files

        text = files("meltiro").joinpath(
            "engine_prompts/checker.md").read_text(encoding="utf-8")
        assert "a quote may come from a supplement's text" in text


class TestAWindowAtASupplementsBoundary:
    TEXT = ("The article.\n\n--- SUPPLEMENT sup1: First ---\nOne.\n\n"
            "--- SUPPLEMENT sup2: Second ---\nTwo words here.")

    def _opening(self, offset):
        from meltiro.checker_prompts import _supplement_opening
        return _supplement_opening(self.TEXT, offset)

    def test_inside_the_article_there_is_none(self):
        assert self._opening(3) is None

    def test_a_window_starting_inside_the_opening_line_names_it(self):
        at = self.TEXT.index("--- SUPPLEMENT sup2")
        assert self._opening(at + 5) == "--- SUPPLEMENT sup2: Second ---"

    def test_a_window_holding_the_whole_line_needs_no_label(self):
        assert self._opening(self.TEXT.index("--- SUPPLEMENT sup2")) is None

    def test_a_window_after_it_names_it(self):
        assert self._opening(self.TEXT.index("words")) == \
            "--- SUPPLEMENT sup2: Second ---"
        assert self._opening(self.TEXT.index("One.")) == \
            "--- SUPPLEMENT sup1: First ---"
