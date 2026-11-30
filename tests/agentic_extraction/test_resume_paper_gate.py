"""A resume must be handed the paper the session started with.

The three config axes a resume is refused on — config_fp, checker_fp, review_fp
— fold in no part of the paper, by design: the config axes say what was asked
and the paper axes say what it was asked of (see
`fingerprint.paper_fingerprint`). So an edited article, a replaced picture
or a rewritten package.json moves none of them, and without a gate of its own a
resume would replay a conversation whose earlier turns quote the OLD paper into
a new one, verifying fresh evidence against different text and shipping one
extraction citing two sources.

`Session.resume` therefore compares the paper's own axes too, through the same
`paper_fingerprint` recipe that recorded them at session start, and names
whichever moved.

Offline: a real Session backs a real Orchestrator, the extractor loop is
stubbed, and no provider is reached.
"""

import pytest

from meltiro.paper import load_paper
from meltiro.checker import CheckerConfig
from meltiro.config_bundle import load_config_bundle
from meltiro.errors import ResumeRefused
from meltiro.orchestrator import Orchestrator
from meltiro.session import Session

pytestmark = pytest.mark.usefixtures("stage_keys")

EXTRACTOR = "claude-opus-4-8"


def _orch(config_dir, bundle_dir, out_dir):
    """An extractor-only Orchestrator (checker and reviewer off)."""
    return Orchestrator(
        load_config_bundle(config_dir), load_paper(bundle_dir), out_dir,
        extractor_model=EXTRACTOR,
        checker_config=CheckerConfig(
            max_tokens=1024, checker_model="claude-sonnet-4-6"),
        review_model=None,
        max_checks_per_field=0, final_review=False,
        max_tool_calls=50,
        extractor_max_tokens=4096,
    )


@pytest.fixture
def paper(tmp_path, paper_minimal_dir, copy_package):
    """A writable copy of the paper package, so a test can edit it mid-run."""
    return copy_package(paper_minimal_dir, tmp_path)


ARTICLE_WORDS = "Retrospective cohort study using linked routine inspection"


def _paused(config_dir, paper, out):
    """A session paused mid-extraction, ready to be resumed."""
    orch = _orch(config_dir, paper, out)
    orch.prepare_new_session()
    return orch.session.session_dir


def test_an_unchanged_paper_resumes(config_dir, paper, tmp_path):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)

    orch = _orch(config_dir, paper, out)
    orch.resume_session(session_dir)  # must not raise
    assert orch.session.meta["status"] == "in_progress"


def test_an_edited_text_refuses_and_names_the_axis(
        config_dir, paper, tmp_path, edit_article):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)

    edit_article(paper, ARTICLE_WORDS, "Prospective cohort study using")

    orch = _orch(config_dir, paper, out)
    with pytest.raises(ResumeRefused) as caught:
        orch.resume_session(session_dir)
    message = str(caught.value)
    assert "the paper changed" in message
    assert "text_fp" in message
    # The axes that did NOT move are not named.
    assert "figures_fp" not in message
    assert "sidecar_fp" not in message


def test_an_edited_sidecar_refuses_and_names_its_own_axis(
        config_dir, paper, tmp_path, edit_sidecar):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)

    edit_sidecar(paper, lambda s: s["source"]["xml"].update(sha256="1" * 64))

    orch = _orch(config_dir, paper, out)
    with pytest.raises(ResumeRefused) as caught:
        orch.resume_session(session_dir)
    message = str(caught.value)
    assert "the paper changed" in message
    assert "sidecar_fp" in message
    assert "text_fp" not in message


def test_a_replaced_picture_refuses_and_names_its_own_axis(
        config_dir, paper, tmp_path):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)

    picture = paper / "table_01.png"
    picture.write_bytes(picture.read_bytes() + b"\0")

    orch = _orch(config_dir, paper, out)
    with pytest.raises(ResumeRefused) as caught:
        orch.resume_session(session_dir)
    message = str(caught.value)
    assert "figures_fp" in message
    assert "text_fp" not in message


def test_the_paper_gate_is_not_the_config_gate(
        config_dir, paper, tmp_path, edit_article):
    """The point of the gate: an edited paper moves NO config axis, so nothing
    the drift gate compares could have caught this."""
    out = tmp_path / "runs"
    orch1 = _orch(config_dir, paper, out)
    orch1.prepare_new_session()
    before = orch1._build_fingerprints()

    edit_article(paper, ARTICLE_WORDS, "Prospective cohort study using")

    after = _orch(config_dir, paper, out)._build_fingerprints()
    assert before == after


class TestAnAxisTheSessionNeverRecorded:
    """A session started before an axis existed cannot answer for it, and the
    refusal says so.

    This is what an upgrade actually looks like: the axes a run records grow,
    and a session paused under the previous engine has no value for the new
    ones. Read as a mismatch, that reports a paper that changed and prescribes
    a fix that cannot work — no paper hashes to a missing value, so the
    operator re-points `--paper` at the original directory and gets the same
    refusal, with nothing naming the real boundary.
    """

    def _paused_without(self, config_dir, paper, out, axes):
        import json

        session_dir = _paused(config_dir, paper, out)
        meta_path = Session.meta_path_for(session_dir)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for axis in axes:
            meta.pop(axis, None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return session_dir

    @pytest.mark.parametrize("axes, named, verb", [
        (["sidecar_fp"], "no sidecar_fp,", "that axis was not written"),
        (["sidecar_fp", "supplements_fp"],
         "no sidecar_fp and supplements_fp,", "those axes were not written"),
        (["text_fp", "sidecar_fp", "supplements_fp"],
         "no text_fp, sidecar_fp and supplements_fp,",
         "those axes were not written"),
    ])
    def test_the_axes_are_named_in_a_sentence(
            self, config_dir, paper, tmp_path, axes, named, verb):
        # An operator reads this, so the list is joined the way a sentence
        # joins one and the verb agrees with it.
        out = tmp_path / "runs"
        session_dir = self._paused_without(config_dir, paper, out, axes)

        orch = _orch(config_dir, paper, out)
        with pytest.raises(ResumeRefused) as caught:
            orch.resume_session(session_dir)
        message = str(caught.value)
        assert named in message
        assert verb in message

    @pytest.mark.parametrize("axes", [
        ["sidecar_fp"], ["supplements_fp"], ["sidecar_fp", "supplements_fp"]])
    def test_it_is_named_as_unsettled_rather_than_moved(
            self, config_dir, paper, tmp_path, axes):
        out = tmp_path / "runs"
        session_dir = self._paused_without(config_dir, paper, out, axes)

        orch = _orch(config_dir, paper, out)
        with pytest.raises(ResumeRefused) as caught:
            orch.resume_session(session_dir)
        message = str(caught.value)
        # The paper did not change, and the message does not say it did.
        assert "the paper changed" not in message
        assert "records no" in message
        for axis in axes:
            assert axis in message
        # Nor does it prescribe the fix that cannot work.
        assert "Point --paper at the original package" not in message

    def test_a_paper_that_really_moved_is_named_too(
            self, config_dir, paper, tmp_path, edit_article):
        """Both facts, and the remedy that can actually work.

        An unrecorded axis does not mask a real change — the moved axis is
        named — but it decides the remedy, because no paper clears a missing
        value. Prescribing `--paper` here sends the operator round a loop:
        they re-point at the original directory and get this refusal again,
        with nothing naming the real boundary.
        """
        out = tmp_path / "runs"
        session_dir = self._paused_without(
            config_dir, paper, out, ["supplements_fp"])
        edit_article(paper, ARTICLE_WORDS, "Prospective cohort study using")

        orch = _orch(config_dir, paper, out)
        with pytest.raises(ResumeRefused) as caught:
            orch.resume_session(session_dir)
        message = str(caught.value)
        assert "records no supplements_fp" in message
        assert "text_fp moved" in message
        assert "Point --paper at the original package" not in message
        assert "Start a fresh session" in message
        # And it does not claim the recorded axes all match, because one did
        # not.
        assert "does record all match" not in message


class TestSupplementsAreCompared:
    """An edited supplement refuses a resume, naming its own axis."""

    @pytest.fixture
    def supplemented_paper(self, tmp_path, paper_supplemented_dir,
                           copy_package):
        return copy_package(paper_supplemented_dir, tmp_path)

    def test_an_edited_supplement_refuses(
            self, config_dir, supplemented_paper, tmp_path, edit_article):
        out = tmp_path / "runs"
        session_dir = _paused(config_dir, supplemented_paper, out)

        edit_article(supplemented_paper, "Turnaround is given per shift",
                     "Turnaround is reported per shift",
                     document="supplements/supplement-1/supplement-1.xml")

        orch = _orch(config_dir, supplemented_paper, out)
        with pytest.raises(ResumeRefused) as caught:
            orch.resume_session(session_dir)
        message = str(caught.value)
        assert "the paper changed" in message
        assert "supplements_fp" in message
        assert "text_fp" not in message

    def test_an_untouched_supplemented_paper_resumes(
            self, config_dir, supplemented_paper, tmp_path):
        out = tmp_path / "runs"
        session_dir = _paused(config_dir, supplemented_paper, out)
        orch = _orch(config_dir, supplemented_paper, out)
        orch.resume_session(session_dir)  # must not raise
        assert orch.session.meta["status"] == "in_progress"


def test_a_session_never_exists_without_its_paper_axes(
        config_dir, paper, tmp_path):
    """The axes are in the session's first write.

    Written afterwards, a session existed in `in_progress` describing no
    input, and a kill in that gap left one that could never be resumed —
    refused for axes it does not record, with a message that blames the engine
    for a session the engine had just made. The window was milliseconds; the
    session it produced was permanent.
    """
    import json

    from meltiro.fingerprint import paper_fingerprint

    out = tmp_path / "runs"
    orch = _orch(config_dir, paper, out)
    orch.prepare_new_session()
    meta = json.loads(
        Session.meta_path_for(orch.session.session_dir).read_text(
            encoding="utf-8"))
    expected = paper_fingerprint(load_paper(paper))
    for axis, value in expected.items():
        assert meta[axis] == value, axis


def test_a_changed_renderer_is_named_as_the_cause(
        config_dir, paper, tmp_path, edit_article, monkeypatch):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)
    # Stand-in for a newer alteksto rendering the same package differently.
    edit_article(paper, ARTICLE_WORDS, "Prospective cohort study using")
    import meltiro.run_log as run_log
    recorded = run_log.alteksto_identity()
    monkeypatch.setattr(run_log, "alteksto_identity", lambda: {
        **recorded, "alteksto_source_hash": "0" * 64})

    orch = _orch(config_dir, paper, out)
    with pytest.raises(ResumeRefused) as caught:
        orch.resume_session(session_dir)
    message = str(caught.value)
    assert "the alteksto that renders the paper changed" in message
    assert "source_hash" in message and "text_fp" in message


def test_an_unchanged_renderer_is_not_blamed(
        config_dir, paper, tmp_path, edit_article):
    out = tmp_path / "runs"
    session_dir = _paused(config_dir, paper, out)
    edit_article(paper, ARTICLE_WORDS, "Prospective cohort study using")
    with pytest.raises(ResumeRefused) as caught:
        _orch(config_dir, paper, out).resume_session(session_dir)
    assert "renders the paper" not in str(caught.value)
