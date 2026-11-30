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
  - `figure_bytes`: every picture of every exhibit, as the image bytes
    alteksto supplies. The first is named by the exhibit's rendition `name`
    (`f1`) and any further ones `f1-2`, `f1-3`; a role is sent each, and
    `<img>name</img>` cites it. A table deposited only as markup has no
    picture and is cited by quoting it. Pictures inside a table's cells or a
    caption (`inline_files`) are named in the text and not attached.
  - `supplements`: one per supplement the package declares, converted or
    not, each shown to a role in a section of its own after the article.
  - `summary`: the abstract, the checker's identity context for study-level
    fields (the checker never reads the paper).

Everything is read once, at load, so the bytes a role is sent are the bytes
hashed into the paper's fingerprint and the session's record.
"""

import dataclasses
import io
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
    inline_files: tuple[str, ...] = ()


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
    inline_files: tuple[str, ...] = ()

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


def picture_names(exhibit):
    """The name each of an exhibit's pictures is cited by: the exhibit's
    own name for the first, then `name-2`, `name-3` and so on."""
    return [exhibit.name if i == 0 else f"{exhibit.name}-{i + 1}"
            for i in range(len(exhibit.files))]


def _picture_bytes(exhibit, file):
    """One of an exhibit's files as alteksto's `image_bytes()` supplies it,
    converted where a model cannot read it as it is. `image_bytes()` reads
    only the first file, so it is asked of a copy holding just this one."""
    return dataclasses.replace(exhibit, files=(file,)).image_bytes()[0]


def _exhibit_maps(exhibits, taken):
    """The maps for one document's exhibits, in reading order, and the name
    clashes a second picture's name would make. Raises `RenditionError` on a
    picture alteksto cannot supply."""
    figures, lines, notes, tables, inline, clashes = {}, {}, {}, {}, [], []
    for exhibit in exhibits:
        line = exhibit_line(exhibit)
        names = picture_names(exhibit)
        for i, (name, file) in enumerate(zip(names, exhibit.files)):
            if i and name in taken:
                clashes.append(name)
            figures[name] = _picture_bytes(exhibit, file)
            lines[name] = (f"{line} (picture {i + 1} of {len(names)})"
                           if len(names) > 1 else line)
            if exhibit.notes:
                notes[name] = exhibit.notes
            if exhibit.html:
                tables[name] = exhibit.html
        if not names:
            lines[exhibit.name] = line
            if exhibit.notes:
                notes[exhibit.name] = exhibit.notes
            if exhibit.html:
                tables[exhibit.name] = exhibit.html
        inline.extend(exhibit.inline_files)
    return figures, lines, notes, tables, tuple(inline), clashes


def _assemble(root, r, sidecar):
    """`(paper, clashes)`."""
    taken = {x.name for x in r.exhibits}
    taken |= {x.name for s in r.supplements for x in s.exhibits}
    figures, lines, notes, tables, inline, clashes = _exhibit_maps(
        r.exhibits, taken)
    supplements = {}
    for number, s in enumerate(r.supplements, 1):
        name = f"sup{number}"
        (s_figures, s_lines, s_notes, s_tables, s_inline,
         s_clashes) = _exhibit_maps(s.exhibits, taken)
        clashes += s_clashes
        supplements[name] = Supplement(
            name=name, title=(s.title or s.source or name).strip(),
            source=s.source, converted=s.converted, reason=s.reason,
            text=s.text or None, figure_bytes=s_figures, exhibits=s_lines,
            exhibit_notes=s_notes, table_html=s_tables, inline_files=s_inline)
    paper = Paper(
        root=root, study_id=r.id, title=r.title or "", doi=r.doi,
        summary=r.abstract, text=r.text, sidecar=sidecar,
        figure_bytes=figures, exhibits=lines, exhibit_notes=notes,
        table_html=tables, supplements=supplements, inline_files=inline)
    return paper, clashes


def _read(path):
    """`(paper, None)`, or `(None, problems)` labelled by which side found
    them: `format` for alteksto's validator and renderer, `meltiro` for
    this pipeline's own refusals."""
    root = Path(path)
    try:
        pkg = package_format.load(root)
        r = rendition.render(pkg)
        paper, clashes = _assemble(root, r, pkg.sidecar)
    except package_format.PackageError as e:
        return None, [("format", str(p)) for p in e.problems]
    except rendition.RenditionError as e:
        return None, [("format", str(e))]
    problems = [("meltiro", f"a second picture would be named {name!r}, "
                 f"which is already an exhibit's name")
                for name in clashes]
    problems += [("meltiro", p) for p in consumer_problems(paper)]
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


# What one message may carry in pictures, from the most restrictive provider
# the registry reaches (Anthropic's documented limits): at most 100 images in
# a request, none over 5 MB as sent (base64), none over 8000 px on a side, and
# none over 2000 px on a side once a request carries more than 20, all within
# a 32 MB request. The extractor and reviewer are each sent every picture in
# one message, so a paper past these would fail on its first call, after
# spend has begun; it is refused at load instead.
MAX_PICTURES = 100
MAX_PICTURE_BYTES = 5 * 1024 * 1024
MAX_PICTURE_SIDE = 8000
MANY_PICTURES = 20
MAX_SIDE_WHEN_MANY = 2000
MAX_PICTURES_BYTES = 32 * 1024 * 1024


def _encoded_size(data):
    return 4 * ((len(data) + 2) // 3)


def _picture_problems(paper):
    pictures = paper.all_figure_bytes()
    problems = []
    count = len(pictures)
    if count > MAX_PICTURES:
        problems.append(
            f"paper {paper.study_id} has {count} pictures, and a message may "
            f"carry at most {MAX_PICTURES}; the extractor and the reviewer are "
            f"each sent all of them in one message.")
    total = sum(_encoded_size(data) for data in pictures.values())
    if total > MAX_PICTURES_BYTES:
        problems.append(
            f"paper {paper.study_id}'s pictures come to {total / 2**20:.1f} MB as "
            f"sent, over the {MAX_PICTURES_BYTES // 2**20} MB a request may "
            f"carry.")
    side_limit = (MAX_SIDE_WHEN_MANY if count > MANY_PICTURES
                  else MAX_PICTURE_SIDE)
    from PIL import Image

    for name, data in pictures.items():
        if _encoded_size(data) > MAX_PICTURE_BYTES:
            problems.append(
                f"picture {name!r} of paper {paper.study_id} is over "
                f"{MAX_PICTURE_BYTES // 2**20} MB as sent.")
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
        if max(width, height) > side_limit:
            why = (f"a message carrying more than {MANY_PICTURES} pictures "
                   f"takes none over {side_limit} px" if count > MANY_PICTURES
                   else f"no picture may be over {side_limit} px")
            problems.append(
                f"picture {name!r} of paper {paper.study_id} is {width}x"
                f"{height} px, and {why}.")
    return problems


def consumer_problems(paper):
    """What THIS pipeline refuses in a package alteksto accepts.

      - pictures a message could not carry (see `MAX_PICTURES` above).
      - a supplement title of more than one line: it is printed inside the
        line that opens the supplement's section, so a break in it would make
        two lines of that one (see `framing.interpolates_text`).
      - text that spells one of the lines this engine writes around a paper
        (see `meltiro.framing`): a forged delimiter moves a boundary a role
        has nothing else to check it against.
    """
    problems = _picture_problems(paper)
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
        sources.append((f"the file name of supplement {name}",
                        supplement.source))
        sources.append((f"the reason supplement {name} was not converted",
                        supplement.reason))
        sources += [(f"the line introducing exhibit {x!r}", line)
                    for x, line in supplement.exhibits.items()]
    names = paper.all_figure_bytes()
    for where, text in sources:
        forged = list(dict.fromkeys(framing.forged_lines(text, names)))
        if forged:
            named = ", ".join(repr(line) for line in forged)
            problems.append(
                f"{where} contains {named}, which this pipeline writes as a "
                f"delimiter around the material it sends a model.")
    return problems
