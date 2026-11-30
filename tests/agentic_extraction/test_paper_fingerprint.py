"""The paper's own fingerprint: which input a run was given.

Every other fingerprint describes the QUESTION. `paper_fp` describes what it
was asked of, and is folded into none of them, so one config over a hundred
papers records one `instrument_fp` and a hundred `paper_fp` values. Four
parts sit under it, so a moved `paper_fp` says which part of the package
changed: the article's rendition text, its pictures, `package.json`, and the
supplements.
"""

import hashlib
import json

import pytest

from meltiro.checker import CheckerConfig
from meltiro.config_bundle import load_config_bundle
from meltiro.fingerprint import paper_fingerprint
from meltiro.orchestrator import Orchestrator
from meltiro.paper import load_paper
from meltiro.run_entry import build_entry

PARTS = ("text_fp", "figures_fp", "sidecar_fp", "supplements_fp")
WORDS = "Retrospective cohort study using linked routine inspection"


def _fp(paper_dir):
    return paper_fingerprint(load_paper(paper_dir))


def _orch(config_dir, paper_dir, out_dir):
    """A prepared dry-run orchestrator over one paper package."""
    config = load_config_bundle(config_dir)
    loop = config.pipeline
    orch = Orchestrator(
        config, load_paper(paper_dir), out_dir,
        extractor_model=loop["extractor_model"],
        checker_config=CheckerConfig(
            max_tokens=1024, checker_model=loop["checker_model"]),
        review_model=loop["review_model"],
        extractor_max_tokens=4096,
        review_max_tokens=4096,
        dry_run=True,
    )
    orch.prepare_new_session()
    return orch


def _renderer():
    """The installed alteksto as a run should record it, read here
    independently of `run_log`: the version the module declares, the commit
    pip recorded installing it from, and a digest of `alteksto.format`."""
    import alteksto
    import alteksto.format
    from importlib import metadata
    from pathlib import Path

    raw = metadata.distribution("alteksto").read_text("direct_url.json")
    commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id") \
        if raw else None
    root = Path(alteksto.format.__file__).parent
    digest = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*.py")
                        if "__pycache__" not in p.parts),
                       key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\x00")
        digest.update(path.read_bytes())
    return {"alteksto_version": alteksto.__version__,
            "alteksto_commit": commit,
            "alteksto_source_hash": digest.hexdigest()}


class TestShape:
    def test_it_returns_five_values_self_prefixed(self, paper_minimal_dir):
        fp = _fp(paper_minimal_dir)
        assert set(fp) == set(PARTS) | {"paper_fp"}
        for name, value in fp.items():
            prefix, _, digest = value.partition(":")
            assert prefix == name
            assert len(digest) == 64
            assert set(digest) <= set("0123456789abcdef")

    def test_content_not_location(self, paper_minimal_dir, tmp_path,
                                  copy_package):
        assert _fp(copy_package(paper_minimal_dir, tmp_path)) == \
            _fp(paper_minimal_dir)

    def test_two_different_papers_differ(
            self, paper_minimal_dir, paper_tables_dir):
        assert _fp(paper_minimal_dir)["paper_fp"] != \
            _fp(paper_tables_dir)["paper_fp"]


class TestEachPartMovesAlone:
    def _assert_only(self, before, after, moved):
        assert after["paper_fp"] != before["paper_fp"]
        for part in PARTS:
            if part == moved:
                assert after[part] != before[part], part
            else:
                assert after[part] == before[part], part

    def test_editing_the_article_moves_only_text_fp(
            self, paper_minimal_dir, tmp_path, copy_package, edit_article):
        paper = copy_package(paper_minimal_dir, tmp_path)
        before = _fp(paper)
        edit_article(paper, WORDS, "Prospective cohort study using")
        self._assert_only(before, _fp(paper), "text_fp")

    def test_replacing_a_picture_moves_only_figures_fp(
            self, paper_minimal_dir, tmp_path, copy_package):
        paper = copy_package(paper_minimal_dir, tmp_path)
        before = _fp(paper)
        picture = paper / "table_01.png"
        picture.write_bytes(picture.read_bytes() + b"\x00")
        self._assert_only(before, _fp(paper), "figures_fp")

    def test_editing_package_json_moves_only_sidecar_fp(
            self, paper_minimal_dir, tmp_path, copy_package, edit_sidecar):
        paper = copy_package(paper_minimal_dir, tmp_path)
        before = _fp(paper)
        edit_sidecar(paper, lambda s: s["source"]["xml"].update(sha256="1" * 64))
        self._assert_only(before, _fp(paper), "sidecar_fp")

    @pytest.mark.parametrize("edit", [
        lambda s: s.update(generated="2027-01-01"),
        lambda s: s.update(alteksto="9.9.9"),
    ])
    def test_what_no_role_sees_moves_nothing(
            self, paper_minimal_dir, tmp_path, copy_package, edit_sidecar,
            edit):
        paper = copy_package(paper_minimal_dir, tmp_path)
        before = _fp(paper)
        edit_sidecar(paper, edit)
        assert _fp(paper) == before

    def test_reformatting_package_json_moves_nothing(
            self, paper_minimal_dir, tmp_path, copy_package):
        paper = copy_package(paper_minimal_dir, tmp_path)
        before = _fp(paper)
        path = paper / "package.json"
        sidecar = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(dict(reversed(list(sidecar.items()))),
                                   indent=8), encoding="utf-8")
        assert _fp(paper) == before

    def test_editing_a_supplement_moves_only_supplements_fp(
            self, paper_supplemented_dir, tmp_path, copy_package,
            edit_article):
        paper = copy_package(paper_supplemented_dir, tmp_path)
        before = _fp(paper)
        edit_article(paper, "Turnaround is given per shift",
                     "Turnaround is reported per shift",
                     document="supplements/supplement-1/supplement-1.xml")
        self._assert_only(before, _fp(paper), "supplements_fp")


class TestAbsenceIsAFact:
    def test_no_pictures_and_no_supplements_still_fingerprint(
            self, paper_unicode_dir):
        paper = load_paper(paper_unicode_dir)
        assert paper.figure_bytes == {} and paper.supplements == {}
        fp = _fp(paper_unicode_dir)
        assert len(fp["figures_fp"].partition(":")[2]) == 64
        assert len(fp["supplements_fp"].partition(":")[2]) == 64


class TestRecordedWithTheRun:
    def test_run_json_carries_them(self, config_dir, paper_minimal_dir,
                                   tmp_path):
        orch = _orch(config_dir, paper_minimal_dir, tmp_path / "runs")
        expected = _fp(paper_minimal_dir)
        with open(orch.session.meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        assert {k: meta[k] for k in expected} == expected
        assert {k: meta[k] for k in _renderer()} == _renderer()

    def test_the_run_log_row_carries_them(
            self, config_dir, paper_minimal_dir, tmp_path):
        orch = _orch(config_dir, paper_minimal_dir, tmp_path / "runs")
        entry = build_entry(orch.session)
        expected = _fp(paper_minimal_dir)
        assert {k: entry[k] for k in expected} == expected
        assert {k: entry[k] for k in _renderer()} == _renderer()

    def test_the_per_image_hashes_are_what_figures_fp_covers(
            self, config_dir, paper_minimal_dir, tmp_path):
        # Both sides against the fixture's own bytes, not a second call of
        # the code under test.
        orch = _orch(config_dir, paper_minimal_dir, tmp_path / "runs")
        raw = (paper_minimal_dir / "table_01.png").read_bytes()
        assert orch.session.meta["image_hashes"] == {
            "table_01": {"sha256": hashlib.sha256(raw).hexdigest(),
                         "byte_length": len(raw)}}
        preimage = json.dumps([["table_01", hashlib.sha256(raw).hexdigest()]],
                              separators=(",", ":"))
        assert _fp(paper_minimal_dir)["figures_fp"] == \
            "figures_fp:" + hashlib.sha256(preimage.encode()).hexdigest()


class TestThePaperIsFoldedIntoNoOtherFingerprint:
    @pytest.fixture
    def two_papers(self, paper_minimal_dir, tmp_path, copy_package,
                   edit_article, edit_sidecar):
        first = copy_package(paper_minimal_dir, tmp_path / "first")
        second = copy_package(paper_minimal_dir, tmp_path / "second")
        edit_article(second, WORDS, "Prospective cohort study using")
        picture = second / "table_01.png"
        picture.write_bytes(picture.read_bytes() + b"\x00")
        edit_sidecar(second, lambda s: s["source"]["xml"].update(sha256="1" * 64))
        return first, second

    def test_the_run_axes_hold_across_papers(
            self, config_dir, two_papers, tmp_path):
        first, second = two_papers
        a = _orch(config_dir, first, tmp_path / "a").session.meta
        b = _orch(config_dir, second, tmp_path / "b").session.meta
        for axis in ("config_fp", "checker_fp", "review_fp", "instrument_fp",
                     "extractor_call_fp", "checker_call_fp", "review_call_fp",
                     "engine_fp", "run_fp"):
            assert a[axis] == b[axis], axis
        for part in ("text_fp", "figures_fp", "sidecar_fp", "paper_fp"):
            assert a[part] != b[part], part
