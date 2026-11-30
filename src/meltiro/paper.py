"""A paper package, as a run reads it.

A paper package is a directory *alteksto* produces: the article as JATS,
its graphics, its supplements, and `package.json` recording identity and
provenance. Papers are copyrighted, so none ships with this code; a run is
handed one when it starts.

meltiro never reads the JATS itself. `alteksto.format.render.render` validates
the package and returns its rendition (see alteksto's `docs/rendition.md`),
and everything a role is shown comes from that one call:

  - `text`: the article as markdown, front matter included. Tables are HTML
    inside it, with their footnotes, so a table's content is quotable. It is
    what the extractor and reviewer read, and (with each converted
    supplement's text after it, see `quote_text`) what every `<q>` quote is
    checked against.
  - `figure_bytes`: every exhibit with a picture, by its rendition `name`,
    as the image bytes alteksto supplies. A role is sent each one, and
    `<img>name</img>` cites it. A table deposited only as markup has no
    picture and is cited by quoting it.
  - `supplements`: one per supplement the package declares, converted or
    not, each shown to a role in a section of its own after the article.
  - `summary`: the abstract, the checker's identity context for study-level
    fields (the checker never reads the paper).

Everything is read once, at load, so the bytes a role is sent are the bytes
hashed into the paper's fingerprint and the session's record.
"""

from dataclasses import dataclass, field
from pathlib import Path

import alteksto

# The old alteksto (0.x) reads schema-2 bundles and has no `alteksto.format`.
if not str(getattr(alteksto, "__version__", "0")).split(".")[0].isdigit() or \
        int(str(alteksto.__version__).split(".")[0]) < 1:
    raise ImportError(
        f"this meltiro needs alteksto 1.0.0a1 or later (alteksto-next); found "
        f"{getattr(alteksto, '__version__', 'an unversioned alteksto')}")

from alteksto.format import package as package_format  # noqa: E402
from alteksto.format import render as rendition  # noqa: E402

from meltiro import framing
from meltiro.errors import PaperError


@dataclass(frozen=True)
class Supplement:
    """One supplement the package declares.

    `name` is `supN`, N its number among the declared supplements, which is
    the prefix alteksto puts on its exhibits' names. `title` is the title the
    paper prints for it, else the file it arrived as. An unconverted
    supplement (a spreadsheet, say) has no text and no exhibits, and
    `reason` says why.
    """

    name: str
    title: str
    source: str
    converted: bool
    reason: str | None
    text: str | None
    figure_bytes: dict[str, bytes] = field(default_factory=dict)
    exhibits: dict[str, str] = field(default_factory=dict)
    exhibit_notes: dict[str, str] = field(default_factory=dict)
    table_html: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Paper:
    """A validated, rendered paper package. Immutable.

    The exhibit maps are keyed by rendition `name`: `figure_bytes` holds the
    exhibits with a picture, `exhibits` every exhibit's printed label and
    caption as one line, `exhibit_notes` and `table_html` the exhibits that
    have them. The article's only; a supplement carries its own.
    """

    root: Path
    study_id: str
    title: str
    doi: str | None
    summary: str | None
    text: str
    sidecar: dict
    figure_bytes: dict[str, bytes]
    exhibits: dict[str, str]
    exhibit_notes: dict[str, str] = field(default_factory=dict)
    table_html: dict[str, str] = field(default_factory=dict)
    supplements: dict[str, Supplement] = field(default_factory=dict)

    @property
    def quote_text(self):
        """What a `<q>` quote is checked against: the article's text, then
        each converted supplement's under the line that opens its section
        in a message, so a checker's window shows which document it is in."""
        parts = [self.text]
        for supplement in self.supplements.values():
            if supplement.text:
                parts.append(framing.supplement_open(supplement.name,
                                                     supplement.title)
                             + "\n" + supplement.text)
        return "\n\n".join(parts)

    def all_figure_bytes(self):
        """Every picture, article and supplements. Names are unique across
        the rendition, so this is a merge, never a resolution."""
        return _merged(self, "figure_bytes")

    def citable_labels(self):
        """The names an `<img>` citation may give: every exhibit a role is
        sent a picture of, normalised."""
        return {normalise_label(name) for name in self.all_figure_bytes()}

    def all_exhibits(self):
        return _merged(self, "exhibits")

    def all_exhibit_notes(self):
        return _merged(self, "exhibit_notes")

    def all_table_html(self):
        return _merged(self, "table_html")


def _merged(paper, attr):
    merged = dict(getattr(paper, attr))
    for supplement in paper.supplements.values():
        merged.update(getattr(supplement, attr))
    return merged


def normalise_label(label):
    """The key an exhibit is looked up by. A model writes a name as it reads
    it, so a citation is matched with surrounding whitespace dropped and
    case ignored."""
    return str(label).strip().lower()


def exhibit_line(exhibit):
    """An exhibit's printed label and caption as one line, or empty."""
    label, caption = exhibit.label.strip(), exhibit.caption.strip()
    if label and caption:
        sep = " " if label[-1] in ".:" else ". "
        return f"{label}{sep}{caption}"
    return label or caption


def _exhibit_maps(exhibits):
    """The four maps for one document's exhibits, in reading order. Raises
    `RenditionError` on a picture alteksto cannot supply."""
    figures, lines, notes, tables = {}, {}, {}, {}
    for exhibit in exhibits:
        if exhibit.files:
            figures[exhibit.name] = exhibit.image_bytes()[0]
        lines[exhibit.name] = exhibit_line(exhibit)
        if exhibit.notes:
            notes[exhibit.name] = exhibit.notes
        if exhibit.html:
            tables[exhibit.name] = exhibit.html
    return figures, lines, notes, tables


def _assemble(root, r, sidecar):
    figures, lines, notes, tables = _exhibit_maps(r.exhibits)
    supplements = {}
    for number, s in enumerate(r.supplements, 1):
        name = f"sup{number}"
        s_figures, s_lines, s_notes, s_tables = _exhibit_maps(s.exhibits)
        supplements[name] = Supplement(
            name=name, title=(s.title or s.source or name).strip(),
            source=s.source, converted=s.converted, reason=s.reason,
            text=s.text or None, figure_bytes=s_figures, exhibits=s_lines,
            exhibit_notes=s_notes, table_html=s_tables)
    return Paper(
        root=root, study_id=r.id, title=r.title or "", doi=r.doi,
        summary=r.abstract, text=r.text, sidecar=sidecar,
        figure_bytes=figures, exhibits=lines, exhibit_notes=notes,
        table_html=tables, supplements=supplements)


def _read(path):
    """`(paper, None)`, or `(None, problems)` labelled by which side found
    them: `format` for alteksto's validator and renderer, `meltiro` for
    this pipeline's own refusals."""
    root = Path(path)
    try:
        pkg = package_format.load(root)
        r = rendition.render(pkg)
        paper = _assemble(root, r, pkg.sidecar)
    except package_format.PackageError as e:
        return None, [("format", str(p)) for p in e.problems]
    except rendition.RenditionError as e:
        return None, [("format", str(e))]
    problems = [("meltiro", p) for p in consumer_problems(paper)]
    return (None, problems) if problems else (paper, None)


def load_paper(path):
    """Load and return a `Paper`. Raises `PaperError` listing every
    problem."""
    paper, problems = _read(path)
    if problems:
        raise PaperError([p for _, p in problems], path=Path(path))
    return paper


def paper_problems(path):
    """Every problem with a package directory, as `(side, problem)` pairs."""
    return _read(path)[1] or []


def consumer_problems(paper):
    """What THIS pipeline refuses in a package alteksto accepts.

      - a supplement title of more than one line: it is printed inside the
        line that opens the supplement's section, so a break in it would make
        two lines of that one (see `framing.interpolates_text`).
      - text that spells one of the lines this engine writes around a paper
        (see `meltiro.framing`): a forged delimiter moves a boundary a role
        has nothing else to check it against.
    """
    problems = []
    for name, supplement in paper.supplements.items():
        if not framing.interpolates_text(supplement.title):
            problems.append(
                f"the title of supplement {name} is not one line, and it is "
                f"printed inside the line that opens its section.")

    sources = [("the article", paper.text)]
    sources += [(f"the line introducing exhibit {name!r}", line)
                for name, line in paper.exhibits.items()]
    for name, supplement in paper.supplements.items():
        sources.append((f"the title of supplement {name}", supplement.title))
        sources.append((f"supplement {name}", supplement.text))
        sources += [(f"the line introducing exhibit {x!r}", line)
                    for x, line in supplement.exhibits.items()]
    for where, text in sources:
        forged = list(dict.fromkeys(framing.forged_lines(text)))
        if forged:
            named = ", ".join(repr(line) for line in forged)
            problems.append(
                f"{where} contains {named}, which this pipeline writes as a "
                f"delimiter around the material it sends a model.")
    return problems
