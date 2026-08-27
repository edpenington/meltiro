"""One read of the paper, and everything a run says about it taken from it.

A bundle's text, its crops, its declaration and its table transcriptions are
read when `load_bundle` opens the directory, and nothing a run sends or hashes
is read from that directory again. The messages every role is sent, the crop
and the transcription the checker is handed again for a citation, the per-crop
digests `run.json` records and every paper axis a resume is gated on are all
taken from what that one read produced.

The alternative is several readings of one directory, each honest about the
moment it happened and none about the others. Three failures follow from it,
and all three are here:

  - a text file whose LINE ENDINGS change moves an axis while every message
    stays byte-identical, so a resume is refused over a difference no role can
    see;
  - a crop REPLACED while a run is starting reaches the model as one image and
    is recorded, hashed and resumed against as another — and the resume gate
    then admits the crop the model never saw and refuses the one it did;
  - a `manifest.json` or a `tables/*.html` REWRITTEN in that same window puts
    an axis on a caption or a table no role read, with the same inversion at
    the gate.

And the count behind all of it: one read per file, over the command an
operator actually runs.

Offline throughout: sessions are real, no provider is reached.
"""

import copy
import hashlib
import json
import shutil

import pytest

from meltiro.bundle import load_bundle
from meltiro.checker import CheckerConfig
from meltiro.config_bundle import load_config_bundle
from meltiro.errors import ResumeRefused
from meltiro.extraction_record import ExtractionRecord
from meltiro.fingerprint import bundle_fingerprint
from meltiro.orchestrator import Orchestrator
from meltiro.prompt_builder import build_initial_user_blocks
from meltiro.session import BUNDLE_AXES, Session

pytestmark = pytest.mark.usefixtures("stage_keys")


def _orch(config_dir, bundle, out_dir, *, checker=False):
    """An Orchestrator over an already-loaded bundle.

    The bundle is passed in rather than a directory, because these tests turn
    on what happens to the directory AFTER it is loaded.
    """
    return Orchestrator(
        load_config_bundle(config_dir), bundle, out_dir,
        extractor_model="claude-opus-4-8",
        checker_config=CheckerConfig(
            max_tokens=1024, checker_model="claude-sonnet-4-6",
            context_chars=0),
        review_model=None,
        max_checks_per_field=2 if checker else 0,
        final_review=False,
        max_tool_calls=50,
        extractor_max_tokens=4096,
    )


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


# ---------------------------------------------------------------------------
# The text a role reads, not the bytes of the file it came out of
# ---------------------------------------------------------------------------

class TestLineEndingsMoveNothing:
    """`text.md` rewritten with CRLF endings: the same paper, every time.

    The loader decodes the file, so the string every role is shown is
    identical either way — and `text_fp` is the digest of that string. Taken
    over the file's raw bytes instead, it moves here, and a resume against the
    same paper is refused for a change no model could observe.
    """

    @pytest.fixture
    def crlf(self, tmp_path, bundle_supplemented_dir):
        paper = _copy(bundle_supplemented_dir, tmp_path / "crlf")
        text = paper / "text.md"
        raw = text.read_bytes()
        assert b"\r\n" not in raw, (
            "the fixture must ship LF endings, or this test compares a "
            "bundle with itself")
        text.write_bytes(raw.replace(b"\n", b"\r\n"))
        return paper

    def test_no_paper_axis_moves(self, bundle_supplemented_dir, crlf):
        assert bundle_fingerprint(load_bundle(crlf)) == \
            bundle_fingerprint(load_bundle(bundle_supplemented_dir))

    def test_the_message_is_identical(
            self, config_dir, bundle_supplemented_dir, crlf, tmp_path):
        def blocks(bundle_dir):
            orch = _orch(config_dir, load_bundle(bundle_dir),
                         tmp_path / f"runs-{bundle_dir.name}")
            return orch._extractor_message()[0]

        assert blocks(crlf) == blocks(bundle_supplemented_dir)

    def test_a_resume_is_admitted(self, config_dir, bundle_supplemented_dir,
                                  crlf, tmp_path):
        # The two halves together: the message did not move, and neither did
        # the gate that decides whether the run may continue.
        out = tmp_path / "runs"
        started = _orch(config_dir, load_bundle(bundle_supplemented_dir), out)
        started.prepare_new_session()

        resumed = _orch(config_dir, load_bundle(crlf), out)
        resumed.resume_session(started.session.session_dir)  # must not raise
        assert resumed.session.meta["status"] == "in_progress"


# ---------------------------------------------------------------------------
# The crop the roles were sent, not whatever the directory holds later
# ---------------------------------------------------------------------------

class TestACropReplacedAfterLoad:
    """A crop overwritten between `load_bundle` and the session's first write.

    Every consumer takes the bytes the bundle read, so the run is wholly about
    the image the roles were shown: the extractor's message carries it, the
    checker is handed it again for a citation, `image_hashes` digests it, and
    `figures_fp` is taken over it. A resume is then admitted for the bundle
    that paper is and refused for the one it is not.

    Read again per consumer, each of those four answers for a different
    moment, and the gate inverts: the crop the model never saw resumes, and
    the crop it did is called a changed paper.
    """

    LABEL = "table_01"

    @pytest.fixture
    def swapped(self, tmp_path, bundle_minimal_dir):
        """A loaded bundle whose crop is then overwritten on disk.

        Returns `(bundle, original_bytes, replacement_bytes, paper_dir,
        pristine_dir)`. `pristine_dir` is an untouched copy, so a test can
        load "the original paper" from somewhere other than the object under
        test.
        """
        paper = _copy(bundle_minimal_dir, tmp_path / "paper")
        pristine = _copy(bundle_minimal_dir, tmp_path / "pristine")
        crop = paper / "figures" / f"{self.LABEL}.png"
        original = crop.read_bytes()

        bundle = load_bundle(paper)

        replacement = original + b"a different crop entirely"
        crop.write_bytes(replacement)
        return bundle, original, replacement, paper, pristine

    def test_the_extractor_message_carries_the_original(
            self, config_dir, swapped, tmp_path, attached_crops):
        bundle, original, replacement, _, _ = swapped
        orch = _orch(config_dir, bundle, tmp_path / "runs")
        assert attached_crops(orch._extractor_message()[0]) == \
            [(self.LABEL, original)]
        assert original != replacement

    def test_the_checkers_attachment_carries_the_original(
            self, config_dir, swapped, tmp_path, attached_crops):
        bundle, original, _, _, _ = swapped
        orch = _orch(config_dir, bundle, tmp_path / "runs", checker=True)
        orch.prepare_new_session()
        record = ExtractionRecord()
        record.apply_update_study(study={
            "sample_size": {"value": 402,
                            "evidence": f"<img>{self.LABEL}</img>"}})
        orch.extraction_record = record

        calls, _ = orch._build_checker_calls(["study.sample_size"])
        assert attached_crops(calls[0]["user_message_blocks"]) == \
            [(self.LABEL, original)]

    def test_the_recorded_digest_and_the_axis_are_the_originals(
            self, config_dir, swapped, tmp_path):
        bundle, original, _, paper, _ = swapped
        orch = _orch(config_dir, bundle, tmp_path / "runs")
        orch.prepare_new_session()
        meta = orch.session.meta

        assert meta["image_hashes"][self.LABEL] == {
            "sha256": hashlib.sha256(original).hexdigest(),
            "byte_length": len(original)}
        # And the axis describes the same image, which is what makes the two
        # one statement about the run rather than two about the directory.
        assert meta["figures_fp"] != \
            bundle_fingerprint(load_bundle(paper))["figures_fp"]

    def test_the_original_paper_resumes_and_the_replacement_does_not(
            self, config_dir, swapped, tmp_path):
        bundle, _, _, paper, pristine = swapped
        out = tmp_path / "runs"
        orch = _orch(config_dir, bundle, out)
        orch.prepare_new_session()
        session_dir = orch.session.session_dir

        # The paper the roles were shown, loaded from a directory this run
        # never touched.
        _orch(config_dir, load_bundle(pristine), out).resume_session(
            session_dir)

        with pytest.raises(ResumeRefused) as caught:
            _orch(config_dir, load_bundle(paper), out).resume_session(
                session_dir)
        assert "figures_fp" in str(caught.value)


# ---------------------------------------------------------------------------
# The axes are in the session's FIRST write
# ---------------------------------------------------------------------------

def test_the_first_write_of_run_json_carries_every_paper_axis(
        config_dir, bundle_supplemented_dir, tmp_path, monkeypatch):
    """Not the end state — the first write.

    A session written without them exists in `in_progress` describing no
    input, and a kill in that gap leaves one that can never be resumed:
    refused for axes it does not record, with a message that sends the
    operator to start fresh. Asserting on `run.json` after the run has
    prepared cannot see that gap, because the second write closes it.
    """
    import meltiro.session as session_module

    writes = []
    real = session_module._atomic_write_json

    def spy(path, data):
        writes.append((str(path), copy.deepcopy(data)))
        return real(path, data)

    monkeypatch.setattr(session_module, "_atomic_write_json", spy)

    bundle = load_bundle(bundle_supplemented_dir)
    _orch(config_dir, bundle, tmp_path / "runs").prepare_new_session()

    first = next(data for path, data in writes
                 if path.endswith("run.json"))
    expected = bundle_fingerprint(load_bundle(bundle_supplemented_dir))
    assert {axis: first.get(axis) for axis in expected} == expected


def test_the_per_crop_digests_are_keyed_in_label_order(
        config_dir, bundle_supplemented_dir, tmp_path):
    """`image_hashes` enumerates by label, whatever order the crops attach in.

    The article's crop is attached first and sorts SECOND on this bundle, so
    the message order and the label order differ — which is the only shape
    that tells a sorted record from one that follows the message.
    """
    orch = _orch(config_dir, load_bundle(bundle_supplemented_dir),
                 tmp_path / "runs")
    orch.prepare_new_session()
    written = json.loads(
        Session.meta_path_for(orch.session.session_dir).read_text(
            encoding="utf-8"))["image_hashes"]

    labels = list(written)
    assert labels == sorted(labels)
    assert labels == ["supplement_a_table_01", "table_01"]


# ---------------------------------------------------------------------------
# A label in the case the paper wrote it
# ---------------------------------------------------------------------------

class TestAMixedCaseLabelIsSpeltOneWay:

    def test_the_message_spells_it_as_the_manifest_does(
            self, mixed_case_paper, attached_crops):
        bundle = load_bundle(mixed_case_paper)
        blocks = build_initial_user_blocks(
            bundle.study_id, bundle.text,
            list(bundle.figure_bytes.items()), bundle.all_exhibits(),
            bundle.all_exhibit_notes(), {})
        assert [label for label, _ in attached_crops(blocks)] == ["Table_01"]

    def test_the_recorded_digests_are_keyed_as_the_message_spells_it(
            self, config_dir, mixed_case_paper, tmp_path):
        # Keyed any other way, the record and the message name two labels for
        # one crop, and the transcript's join below finds neither.
        orch = _orch(config_dir, load_bundle(mixed_case_paper),
                     tmp_path / "runs")
        orch.prepare_new_session()
        assert list(orch.session.meta["image_hashes"]) == ["Table_01"]

    def test_the_transcripts_figures_table_joins(
            self, config_dir, mixed_case_paper, tmp_path):
        from meltiro.transcript import render_transcript

        orch = _orch(config_dir, load_bundle(mixed_case_paper),
                     tmp_path / "runs")
        orch.prepare_new_session()
        crop = (mixed_case_paper / "figures" / "Table_01.png").read_bytes()

        row = next(
            line for line
            in render_transcript(orch.session.session_dir).splitlines()
            if line.startswith("| `Table_01`"))
        # The digest cell is populated, which it is only if the exhibit record
        # and the per-crop digests agree on how the label is spelt.
        assert hashlib.sha256(crop).hexdigest() in row
        assert str(len(crop)) in row


# ---------------------------------------------------------------------------
# Which axes the gate compares
# ---------------------------------------------------------------------------

class TestTheGateComparesTheFiveAxes:

    def test_bundle_fp_is_not_among_them(self):
        # `bundle_fp` is a digest OF the five, so comparing it would refuse a
        # changed paper without saying which part changed, and comparing both
        # would report one drift twice.
        assert "bundle_fp" not in BUNDLE_AXES
        assert set(BUNDLE_AXES) == {"text_fp", "figures_fp", "manifest_fp",
                                    "tables_fp", "supplements_fp"}

    def test_the_comparison_reads_exactly_those_axes(
            self, config_dir, bundle_supplemented_dir, tmp_path,
            monkeypatch):
        """Every axis in the tuple is compared, and nothing outside it is.

        Membership of the constant is not the comparison: a gate reading a
        narrower set of keys, or reaching past the tuple to `bundle_fp`, keeps
        the constant exactly as it is.
        """
        out = tmp_path / "runs"
        started = _orch(config_dir, load_bundle(bundle_supplemented_dir), out)
        started.prepare_new_session()
        session_dir = started.session.session_dir
        meta_path = Session.meta_path_for(session_dir)
        recorded = json.loads(meta_path.read_text(encoding="utf-8"))

        def resume_with(meta):
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            orch = _orch(config_dir, load_bundle(bundle_supplemented_dir),
                         out)
            orch.resume_session(session_dir)

        for axis in BUNDLE_AXES:
            with pytest.raises(ResumeRefused, match=axis):
                resume_with({**recorded, axis: f"{axis}:" + "0" * 64})

        # And `bundle_fp` is outside the comparison: a session whose composite
        # says something else still resumes, because the five it is derived
        # from all match.
        resume_with({**recorded, "bundle_fp": "bundle_fp:" + "0" * 64})


class TestTheDeclarationAndTheTablesRewrittenAfterLoad:
    """`manifest.json` and a `tables/*.html` overwritten after `load_bundle`.

    A caption tells a role which exhibit it is looking at and a transcription
    is what it reads a cell out of, so both are material the run put in front
    of its models — and both belong to a paper axis. Read again when the axis
    is computed, the axis describes a file no role was shown, and the resume
    gate then admits the paper the run was not run on.

    The article's and a supplement's, because `tables_fp` and `supplements_fp`
    are separate components and a fix to one is not a fix to the other.
    """

    ARTICLE_TABLE = "tables/table_01.html"
    SUPPLEMENT_TABLE = ("supplements/supplement_a/tables/"
                        "supplement_a_table_01.html")

    @pytest.fixture
    def rewritten(self, tmp_path, bundle_supplemented_dir):
        """A loaded bundle whose declaration and tables are then overwritten.

        Returns `(bundle, originals, paper_dir, pristine_dir)`, `originals`
        being the strings the load actually read.
        """
        paper = _copy(bundle_supplemented_dir, tmp_path / "paper")
        pristine = _copy(bundle_supplemented_dir, tmp_path / "pristine")

        manifest_path = paper / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        originals = {
            "caption": manifest["exhibits"][0]["caption"],
            self.ARTICLE_TABLE: (paper / self.ARTICLE_TABLE).read_text(
                encoding="utf-8").strip(),
            self.SUPPLEMENT_TABLE: (paper / self.SUPPLEMENT_TABLE).read_text(
                encoding="utf-8").strip(),
        }

        bundle = load_bundle(paper)

        manifest["exhibits"][0]["caption"] = "Table 1. A different exhibit"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        for where in (self.ARTICLE_TABLE, self.SUPPLEMENT_TABLE):
            (paper / where).write_text(
                "<table><tr><td>a different reading</td></tr></table>",
                encoding="utf-8")
        return bundle, originals, paper, pristine

    def _text_blocks(self, blocks):
        return [b["text"] for b in blocks if b.get("type") == "text"]

    def test_the_extractor_message_carries_the_originals(
            self, config_dir, rewritten, tmp_path):
        bundle, originals, _, _ = rewritten
        orch = _orch(config_dir, bundle, tmp_path / "runs")
        message = "\n\n".join(
            self._text_blocks(orch._extractor_message()[0]))
        for original in originals.values():
            assert original in message
        assert "a different reading" not in message
        assert "A different exhibit" not in message

    def test_the_checkers_transcription_block_carries_the_original(
            self, config_dir, rewritten, tmp_path):
        bundle, originals, _, _ = rewritten
        orch = _orch(config_dir, bundle, tmp_path / "runs", checker=True)
        orch.prepare_new_session()
        record = ExtractionRecord()
        record.apply_update_study(study={
            "sample_size": {
                "value": 402,
                "evidence": "<img>supplement_a_table_01</img>"}})
        orch.extraction_record = record

        calls, _ = orch._build_checker_calls(["study.sample_size"])
        block = next(
            text for text in
            self._text_blocks(calls[0]["user_message_blocks"])
            if text.startswith("[supplement_a_table_01]"))
        assert originals[self.SUPPLEMENT_TABLE] in block
        assert "a different reading" not in block

    def test_every_axis_is_the_one_the_run_was_given(
            self, config_dir, rewritten, tmp_path):
        bundle, _, paper, _ = rewritten
        orch = _orch(config_dir, bundle, tmp_path / "runs")
        orch.prepare_new_session()
        meta = orch.session.meta

        assert meta == {**meta, **bundle_fingerprint(bundle)}
        # And the directory as it now stands hashes to something else on
        # exactly the three axes the rewrite touched, which is what makes the
        # assertion above about the load rather than about nothing.
        on_disk = bundle_fingerprint(load_bundle(paper))
        for axis in ("manifest_fp", "tables_fp", "supplements_fp"):
            assert meta[axis] != on_disk[axis], axis
        assert meta["text_fp"] == on_disk["text_fp"]
        assert meta["figures_fp"] == on_disk["figures_fp"]

    def test_the_original_paper_resumes_and_the_rewrite_does_not(
            self, config_dir, rewritten, tmp_path):
        bundle, _, paper, pristine = rewritten
        out = tmp_path / "runs"
        orch = _orch(config_dir, bundle, out)
        orch.prepare_new_session()
        session_dir = orch.session.session_dir

        _orch(config_dir, load_bundle(pristine), out).resume_session(
            session_dir)

        with pytest.raises(ResumeRefused) as caught:
            _orch(config_dir, load_bundle(paper), out).resume_session(
                session_dir)
        message = str(caught.value)
        for axis in ("manifest_fp", "tables_fp", "supplements_fp"):
            assert axis in message, axis


def test_each_transcription_is_read_once_across_a_whole_dry_run(
        config_dir, bundle_supplemented_dir, tmp_path, capsys, monkeypatch):
    """One read per file, counted over the command an operator runs.

    The message, the loader's refusal and `tables_fp` each asked the directory
    their own question, so one `extract --dry-run` opened every
    `tables/*.html` three times and three answers stood where one paper's
    content should. Counted at the reader, so a fourth caller anywhere shows
    up here.
    """
    from meltiro import bundle as bundle_module
    from meltiro import cli

    reads = []
    real = bundle_module.read_transcription

    def counting(path):
        reads.append(str(path))
        return real(path)

    monkeypatch.setattr(bundle_module, "read_transcription", counting)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["extract",
                  "--config", str(config_dir),
                  "--paper", str(bundle_supplemented_dir),
                  "--out", str(tmp_path / "runs"),
                  "--dry-run"])
    assert (exit_info.value.code or 0) == 0
    capsys.readouterr()

    assert sorted(reads) == sorted(set(reads)), reads
    # The bundle really does carry transcriptions, in two documents, or a
    # count of one each is a count of nothing.
    assert len(reads) == 2
