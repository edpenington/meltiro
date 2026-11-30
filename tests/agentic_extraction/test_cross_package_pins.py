"""Two invariants nothing else would notice breaking.

The first is a SEAM: meltiro hashes a figure's bytes to record which crop each
role was sent, and direktoro hashes the same bytes to stub them out of the wire
log. A reader following an attachment in `api_calls.jsonl` back to the labelled
crop in `meta.image_hashes` is matching one digest against the other, which
works only while both sides hash the same bytes the same way. Neither package's
tests can see the other's recipe, so the equality is asserted here, where both
are importable — this repo owns the seam because it is the one that reads
across it.

The second is an ORDERING. A paper's pictures attach in the rendition's
reading order, and are hashed as sorted `(name, sha256)` pairs, so
`figures_fp`, a published fingerprint, does not depend on the order they were
handed over in. These tests use names whose reading order and sorted order
differ, which is the only shape that tells the two apart.
"""

import dataclasses
import hashlib

import pytest

from direktoro import redact_messages
from meltiro.paper import load_paper
from meltiro.fingerprint import paper_fingerprint, figure_hashes


# A real PNG, small enough to inline. Any bytes would do for the digest
# comparison; a plausible file keeps the fixture honest about what is hashed.
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753"
    "de0000000c4944415408d76360606000000004000180fd7f2c0000000049454e"
    "44ae426082")


# ---------------------------------------------------------------------------
# One recipe, two packages
# ---------------------------------------------------------------------------

class TestTheFigureDigestSeamHolds:
    """meltiro's `figure_hashes` and direktoro's `image_ref` redaction must
    produce the SAME digest for the same bytes.

    `Session.capture_image_hashes` records the first at session start; the wire
    log carries the second on every call that sent the image. Both describe one
    crop, so two recipes that diverged would leave a reader unable to tell
    which labelled exhibit a call's attachment was — or, worse, agree by
    accident today and stop agreeing on an upgrade nobody connected to this."""

    def _direktoro_digest(self, raw):
        """The sha256 direktoro puts in an `image_ref`, through its own path.

        Built by handing it a message carrying the image exactly as an adapter
        would, and reading the stub back out: asserting against a
        reimplementation of the recipe would pin this test's arithmetic rather
        than direktoro's.
        """
        import base64

        redacted = redact_messages([{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(raw).decode("ascii"),
                },
            }],
        }])
        stub, = redacted[0]["content"]
        assert stub["type"] == "image_ref"
        return stub

    def test_the_two_digests_of_one_figure_agree(self, tmp_path):
        mine = figure_hashes({"table_01": _PNG})["table_01"]
        theirs = self._direktoro_digest(_PNG)

        assert mine["sha256"] == theirs["sha256"]
        assert mine["byte_length"] == theirs["byte_length"]

    def test_they_agree_on_a_different_figure_too(self, tmp_path):
        # A single fixture could agree by both being wrong in the same way (a
        # constant, a truncation). A second, different payload rules that out.
        other = _PNG + b"trailing bytes that change the digest"

        assert figure_hashes({"figure_09": other})[
            "figure_09"]["sha256"] == \
            self._direktoro_digest(other)["sha256"]

    def test_the_recipe_is_a_plain_sha256_of_the_file_bytes(self, tmp_path):
        # And what BOTH of them are: the digest of the bytes on disk, with no
        # framing, prefix or re-encoding in between. That is what makes the
        # equality above reproducible by a third party holding the PNG.
        assert figure_hashes({"table_02": _PNG})[
            "table_02"]["sha256"] == hashlib.sha256(_PNG).hexdigest()


# ---------------------------------------------------------------------------
# Pictures attach in reading order and hash in name order
# ---------------------------------------------------------------------------

@pytest.fixture
def out_of_order_paper(tmp_path, make_package):
    """A package whose pictures' reading order reverses their sorted order."""
    labels = ["fig_c", "fig_b", "fig_a"]
    body = "".join(
        f'<fig id="{label}"><label>Figure {i}</label><caption><p>Caption '
        f'for {label}.</p></caption><graphic xlink:href="{label}.png"/></fig>'
        for i, label in enumerate(labels, 1))
    files = {f"{label}.png": _PNG + bytes([i])
             for i, label in enumerate(labels)}
    return make_package(tmp_path, "syn-order", body=body, files=files), labels


class TestPictureOrder:

    def test_the_loaded_paper_keeps_reading_order(self, out_of_order_paper):
        path, labels = out_of_order_paper
        paper = load_paper(path)
        assert list(paper.figure_bytes) == labels
        assert list(paper.exhibits) == labels
        for label, caption in paper.exhibits.items():
            # The caption is markdown, as the rendition writes it.
            assert label.replace("_", "\\_") in caption

    def test_figures_fp_does_not_depend_on_enumeration_order(
            self, out_of_order_paper):
        path, labels = out_of_order_paper
        paper = load_paper(path)
        as_loaded = paper_fingerprint(paper)["figures_fp"]
        shuffled = dataclasses.replace(paper, figure_bytes={
            label: paper.figure_bytes[label]
            for label in reversed(list(paper.figure_bytes))})
        assert list(shuffled.figure_bytes) != list(paper.figure_bytes)
        assert paper_fingerprint(shuffled)["figures_fp"] == as_loaded

    def test_the_fingerprint_still_moves_when_a_picture_moves(
            self, out_of_order_paper):
        path, labels = out_of_order_paper
        before = paper_fingerprint(load_paper(path))["figures_fp"]
        (path / "fig_b.png").write_bytes(_PNG + b"recropped")
        assert paper_fingerprint(load_paper(path))["figures_fp"] != before
