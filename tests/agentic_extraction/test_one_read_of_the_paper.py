"""One read of the paper, and everything a run says about it taken from it.

A package is rendered, and its pictures read, when `load_paper` opens the
directory; nothing a run sends or hashes is read from that directory again.
The messages every role is sent, the picture the checker is handed again for
a citation, the per-picture digests `run.json` records and every paper axis a
resume is gated on are all taken from that one read. Read again per consumer,
a picture replaced while a run is starting would reach the model as one image
and be recorded, hashed and resumed against as another.

Offline throughout: sessions are real, no provider is reached.
"""

import copy
import hashlib
import json

import pytest

from meltiro.paper import load_paper
from meltiro.checker import CheckerConfig
from meltiro.config_bundle import load_config_bundle
from meltiro.errors import ResumeRefused
from meltiro.extraction_record import ExtractionRecord
from meltiro.fingerprint import paper_fingerprint
from meltiro.orchestrator import Orchestrator
from meltiro.session import PAPER_AXES, Session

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


# ---------------------------------------------------------------------------
# The crop the roles were sent, not whatever the directory holds later
# ---------------------------------------------------------------------------

class TestACropReplacedAfterLoad:
    """A crop overwritten between `load_paper` and the session's first write.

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
    def swapped(self, tmp_path, paper_minimal_dir, copy_package):
        """A loaded bundle whose crop is then overwritten on disk.

        Returns `(bundle, original_bytes, replacement_bytes, paper_dir,
        pristine_dir)`. `pristine_dir` is an untouched copy, so a test can
        load "the original paper" from somewhere other than the object under
        test.
        """
        paper = copy_package(paper_minimal_dir, tmp_path / "paper")
        pristine = copy_package(paper_minimal_dir, tmp_path / "pristine")
        crop = paper / f"{self.LABEL}.png"
        original = crop.read_bytes()

        bundle = load_paper(paper)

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
            paper_fingerprint(load_paper(paper))["figures_fp"]

    def test_the_original_paper_resumes_and_the_replacement_does_not(
            self, config_dir, swapped, tmp_path):
        bundle, _, _, paper, pristine = swapped
        out = tmp_path / "runs"
        orch = _orch(config_dir, bundle, out)
        orch.prepare_new_session()
        session_dir = orch.session.session_dir

        # The paper the roles were shown, loaded from a directory this run
        # never touched.
        _orch(config_dir, load_paper(pristine), out).resume_session(
            session_dir)

        with pytest.raises(ResumeRefused) as caught:
            _orch(config_dir, load_paper(paper), out).resume_session(
                session_dir)
        assert "figures_fp" in str(caught.value)


# ---------------------------------------------------------------------------
# The axes are in the session's FIRST write
# ---------------------------------------------------------------------------

def test_the_first_write_of_run_json_carries_every_paper_axis(
        config_dir, paper_supplemented_dir, tmp_path, monkeypatch):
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

    bundle = load_paper(paper_supplemented_dir)
    _orch(config_dir, bundle, tmp_path / "runs").prepare_new_session()

    first = next(data for path, data in writes
                 if path.endswith("run.json"))
    expected = paper_fingerprint(load_paper(paper_supplemented_dir))
    assert {axis: first.get(axis) for axis in expected} == expected


def test_the_per_crop_digests_are_keyed_in_label_order(
        config_dir, paper_supplemented_dir, tmp_path):
    """`image_hashes` enumerates by label, whatever order the crops attach in.

    The article's picture is attached first and sorts SECOND on this paper,
    so the message order and the name order differ — which is the only shape
    that tells a sorted record from one that follows the message.
    """
    orch = _orch(config_dir, load_paper(paper_supplemented_dir),
                 tmp_path / "runs")
    orch.prepare_new_session()
    written = json.loads(
        Session.meta_path_for(orch.session.session_dir).read_text(
            encoding="utf-8"))["image_hashes"]

    labels = list(written)
    assert labels == sorted(labels)
    assert labels == ["sup1-table_s1", "table_01"]


# ---------------------------------------------------------------------------
# Which axes the gate compares
# ---------------------------------------------------------------------------

class TestTheGateComparesThePaperAxes:

    def test_paper_fp_is_not_among_them(self):
        # `paper_fp` is a digest OF the others, so comparing it would refuse a
        # changed paper without saying which part changed.
        assert "paper_fp" not in PAPER_AXES
        assert set(PAPER_AXES) == {"text_fp", "figures_fp", "sidecar_fp",
                                    "supplements_fp"}

    def test_the_comparison_reads_exactly_those_axes(
            self, config_dir, paper_supplemented_dir, tmp_path,
            monkeypatch):
        """Every axis in the tuple is compared, and nothing outside it is.

        Membership of the constant is not the comparison: a gate reading a
        narrower set of keys, or reaching past the tuple to `paper_fp`, keeps
        the constant exactly as it is.
        """
        out = tmp_path / "runs"
        started = _orch(config_dir, load_paper(paper_supplemented_dir), out)
        started.prepare_new_session()
        session_dir = started.session.session_dir
        meta_path = Session.meta_path_for(session_dir)
        recorded = json.loads(meta_path.read_text(encoding="utf-8"))

        def resume_with(meta):
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            orch = _orch(config_dir, load_paper(paper_supplemented_dir),
                         out)
            orch.resume_session(session_dir)

        for axis in PAPER_AXES:
            with pytest.raises(ResumeRefused, match=axis):
                resume_with({**recorded, axis: f"{axis}:" + "0" * 64})

        # And `paper_fp` is outside the comparison: a session whose composite
        # says something else still resumes, because the axes it is derived
        # from all match.
        resume_with({**recorded, "paper_fp": "paper_fp:" + "0" * 64})
