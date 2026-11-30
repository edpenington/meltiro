"""Paper bundle: the input one run is given, and what is done with it here.

A paper bundle is a self-contained directory holding one paper: its full
text as markdown, the cropped tables and figures, and a manifest naming
them. Papers are copyrighted, so they are NEVER shipped with the code; a
run is handed one at the moment it starts.

    my-paper/
      manifest.json     identity and the exhibit declaration
      text.md           the paper's full text as markdown
      figures/          cropped tables and figures
      tables/           table exhibits' content as text
      supplements.json  what supplementary material is carried
      supplements/      one directory per supplement

The format belongs to *alteksto* (github.com/edpenington/alteksto), which
specifies it in `docs/bundle.md`, produces bundles to it, and enforces it —
which of those six entries is required, what may sit in each, and what
the manifest holds are all read there. `alteksto.bundle.validate_bundle` is
the first verdict `load_bundle` refuses behind, so nothing this package
accepts is outside that specification; `consumer_problems` is the second,
the three refusals this pipeline adds for its own reasons. Anyone
assembling a bundle, from a PDF or by hand, builds to the format.

What this module adds is what a valid bundle MEANS to a run:

  - `id` names the session directory (`{out}/{study_id}/...`), which is what
    the format's constraint on it is for: it is a path component here.
  - `text.md` is the article's text as the models are shown it, and the
    authority every `<q>` quote in the evidence is checked against, verbatim
    and markdown syntax included (`quote_check.py`). A supplement's prose is
    shown too, in a section of its own, and is not that authority.
  - each `figures/<label>.png` is attached to the message under its label,
    and that label is the token a model cites as `<img>label</img>`: the
    filename stem already IS the citation.
  - each `tables/<label>.html` is the content of that exhibit as text, and it
    rides in the message beside the crop under the same label. It is carried
    verbatim: the markup a bundle passes validation with is the markup a
    model reads, so the bytes shown are the bytes the producing route checked
    against the page. Rendering it to a pipe table would flatten exactly what
    the format chose HTML to keep, which is that a printed header can span
    columns and a stub can span rows. It does not change what a citation is —
    a fact taken from an exhibit is still cited `<img>label</img>`, because
    the crop is still what the exhibit IS and the transcription is a reading
    of it.
  - an exhibit's `caption` introduces its crop in the message, so a model
    reading `[table_01]` can tell which exhibit it is looking at, and its
    `notes` (the footnote the paper prints under the exhibit, which the crop
    normally carries as pixels and `text.md` does not carry at all) follows
    the caption as text, so small print does not have to be read off the
    image.
  - a supplement is the paper's supplementary material, and a run is given
    it the way it is given the article: its prose in the message under the
    title the paper prints for it, its crops attached, its transcriptions
    beside them. It arrives in a section of its own rather than merged into
    the article, because the two are different artefacts — a supplement is
    often not reviewed to the article's standard and can be revised after
    publication — and a value read from one is a claim about that document.
    The message is where that distinction is kept, since a label alone
    cannot carry it.

    A supplement's exhibits DO join the article's flat maps, because the
    format makes an exhibit label unique across the whole bundle
    (`_cross_check_label_uniqueness` in alteksto's `bundle.py`, checked
    against the installed 0.3.0 — a rule the maps DEPEND on, so a change to
    it belongs with a change here): one label means one exhibit wherever it
    sits, so `<img>label</img>` resolves without ambiguity and every
    consumer of those maps is untouched. What the message groups, the
    citation does not have to.

    A supplement's prose is NOT joined to `text.md`, and no `<q>` is ever
    checked against it. `text.md` stays the article's alone, so a consumer
    identifying the paper by `text_fp` is unmoved by a supplement landing —
    and so that a quote certified verbatim is always a claim about the
    article. Reading a supplement is what `<img>` on its exhibits is for.
  - `summary` is the CHECKER's identity context for study-level fields (the
    checker never reads the paper). For a published paper that is the
    abstract; for grey literature an executive summary or a couple of
    hand-written sentences. When absent, the pipeline falls back to the
    extracted `role: summary` field (see template.py); when neither exists
    it DEGRADES rather than failing — the checker is given the title and
    DOI as minimal identity context, which says which paper this is but not
    what it found, and the run records an `identity-degradation` warning
    saying so (`Orchestrator._degraded_identity_context`).

Nothing in `summary` is consulted at all on a run with no checker
(`max_checks_per_field: 0`): the identity context exists to be sent to the
checker, so a bundle with no summary and no populated summary field runs
clean under that configuration.

No check anywhere reads the pixels. A crop that clips its header row, or
catches the wrong table, is a valid bundle. Whether the paper holds an
exhibit nobody cropped is asked of the model that reads the paper (the
extraction template's initial-check block); whether a crop is any good
stays a human or agent job, on the producing side.

Two entry points. `load_bundle(path)` returns a frozen `PaperBundle`, or
raises `BundleError` carrying every problem the format reported — or, for a
bundle the format accepts, every problem this consumer found — never just
the first. `bundle_problems(path)` returns the same problems labelled by
which side found them, for a report that loads nothing.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from alteksto import bundle as paper_bundle_format

from meltiro import framing
from meltiro.errors import BundleError


@dataclass(frozen=True)
class Supplement:
    """One supplement of a bundle: a paper-like unit with no identity.

    Shaped like the bundle around it minus the identity it does not have. A
    supplement has no id, no DOI and no title page; `title` is what the
    PAPER calls it ("Supplement 3. Characteristics of included studies"),
    which is what a reader choosing between supplements chooses on, and
    `name` is the directory and the token it is asked for by.

    `text` is optional where the article's is required: a supplement that is
    a run of data tables prints no prose, and inventing one would mean
    inventing the prose. None means it printed none; it is never an empty
    string.

    The four exhibit maps are the article's four, on the article's terms, so
    a caller that can read one can read the other.
    """

    name: str
    title: str
    text: str | None
    figures: dict[str, Path]
    # Its crops' bytes, on the article's terms (see `PaperBundle`).
    figure_bytes: dict[str, bytes]
    exhibits: dict[str, str]
    exhibit_notes: dict[str, str] = field(default_factory=dict)
    tables: dict[str, Path] = field(default_factory=dict)
    # Its transcriptions' text, on the article's terms.
    table_text: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PaperBundle:
    """A validated, loaded paper bundle. Immutable."""

    root: Path
    study_id: str
    title: str
    doi: str | None
    summary: str | None
    text: str
    # `manifest.json` as parsed, whole. The named fields above are the parts
    # this pipeline reads by name; this is the document `manifest_fp` digests,
    # carried so the axis names the manifest the run was handed rather than
    # whatever the file says by the time the axis is written.
    manifest: dict
    figures: dict[str, Path]  # label -> png path, sorted by label
    # label -> the crop's bytes, on `figures`' keys and in its order. The
    # crops are read HERE, once, when the bundle is loaded, and every consumer
    # takes them from this map: the extractor's and reviewer's opening
    # messages, the crop the checker attaches for a citation, the per-crop
    # digests a session records, and `figures_fp`. One read is what makes
    # those four the same statement — a second read of the directory would
    # describe a later moment than the message did, so a crop replaced while
    # a run was building would reach a role as one image and be recorded,
    # hashed and resumed against as another.
    figure_bytes: dict[str, bytes]
    # label -> caption, sorted by label. Validation guarantees these are the
    # same labels `figures` carries, so the two maps stay in lockstep.
    exhibits: dict[str, str]
    # label -> the exhibit's printed footnote, for the exhibits that print
    # one. A separate map rather than a richer `exhibits` value: an exhibit
    # without a footnote is simply absent here, so a caller reads "no
    # footnote" as a missing key rather than as a None it has to test for.
    # The empty default carries that reading one step further: a bundle whose
    # exhibits print nothing has no footnote map to name.
    exhibit_notes: dict[str, str] = field(default_factory=dict)
    # label -> the path of that exhibit's table transcription, for the
    # exhibits that carry one. Absence is the format's only signal here and a
    # strong one, so it is carried the way the footnote is: a missing key
    # means the crop is the content. The path is kept for naming the file in a
    # problem report; what a role reads is `table_text` beside it.
    tables: dict[str, Path] = field(default_factory=dict)
    # label -> that transcription's text, on `tables`' keys, read HERE by
    # `read_transcription` and read nowhere else. It is the string the message
    # carries, the string the checker is handed again for a citation, the
    # string the loader's refusal inspects and the string `tables_fp` digests,
    # so those four are one statement about the paper. On the crops' terms
    # (see `figure_bytes`) and for the crops' reason: a file rewritten while a
    # run is starting would otherwise reach a role as one table and be hashed
    # and resumed against as another.
    table_text: dict[str, str] = field(default_factory=dict)
    # name -> Supplement, ordered by name. Empty for the ordinary paper,
    # which carries the article alone. Kept as its own map rather than
    # merged into the four above: the maps say what an `<img>` label
    # resolves to, and this says which document each exhibit came out of,
    # which is what the message has to keep apart.
    supplements: dict[str, "Supplement"] = field(default_factory=dict)

    def all_figures(self):
        """Every crop in the bundle, article and supplements, label to path.

        The format makes a label unique across the whole bundle (see
        `_merged`), so this is a merge and never a resolution: no key here
        can be claimed twice.
        It is what an `<img>` citation is validated against and what the
        checker attaches from, both of which ask only "which file is this
        label", never "which document is it in".
        """
        return _merged(self.figures, "figures", self.supplements)

    def all_figure_bytes(self):
        """Every crop's bytes, article and supplements, label to bytes.

        `all_figures()`'s map with the file's content in place of its path,
        for the consumers that need the image rather than its name.
        """
        return _merged(self.figure_bytes, "figure_bytes", self.supplements)

    def citable_labels(self):
        """The normalised labels an `<img>` citation may name.

        Every crop in the bundle, article and supplements, under the key
        `normalise_label` defines. ONE definition, because a run's dispatcher
        and the re-validation of a finished extraction have to admit the same
        citations: a set narrower here than there reports an output a run
        wrote and accepted as invalid.
        """
        return {normalise_label(label) for label in self.all_figures()}

    def all_exhibits(self):
        """Every exhibit's caption, article and supplements."""
        return _merged(self.exhibits, "exhibits", self.supplements)

    def all_exhibit_notes(self):
        """Every exhibit's printed footnote, article and supplements."""
        return _merged(self.exhibit_notes, "exhibit_notes", self.supplements)

    def all_tables(self):
        """Every transcription's path, article and supplements."""
        return _merged(self.tables, "tables", self.supplements)

    def all_table_text(self):
        """Every transcription's text, article and supplements.

        `all_tables()`'s map with the file's content in place of its path,
        for the consumers that read the table rather than name the file.
        """
        return _merged(self.table_text, "table_text", self.supplements)


def _merged(article_map, attr, supplements):
    """`article_map` plus the same map from every supplement, by label.

    The result is re-keyed in sorted label order, so one bundle enumerates
    identically whatever order the maps were merged in. Merge order could
    only decide precedence between two entries for one label, and there are
    none: the format holds a label to one exhibit across the whole bundle
    (`_cross_check_label_uniqueness` in alteksto's `bundle.py`, checked
    against the installed 0.3.0), a rule this merge DEPENDS on, so a change
    to it belongs with a change here.
    """
    merged = dict(article_map)
    for name in sorted(supplements):
        merged.update(getattr(supplements[name], attr))
    return {label: merged[label] for label in sorted(merged)}


def _load_supplements(root):
    """`{name: Supplement}` for the bundle at `root`, ordered by name.

    Empty for the ordinary paper: no `supplements.json` means the bundle
    carries the article alone. Reached only after `validate_bundle` has
    passed, so the
    declaration parses, its every entry has its directory, and each
    directory's contents are bound to what that entry declares — none of
    which is re-checked here.

    Which directories are supplements is `supplement_dirs`' answer, and each
    one's assets are read by handing its path back to the same two functions
    the article's are read with. That is the whole reason a supplement
    directory is shaped like the bundle around it, and it is why nothing
    here restates a rule about what lives where.
    """
    declaration = root / "supplements.json"
    if not declaration.is_file():
        return {}

    declared = json.loads(declaration.read_text(encoding="utf-8"))
    dirs = paper_bundle_format.supplement_dirs(root)

    supplements = {}
    for entry in sorted(declared["supplements"], key=lambda e: e["name"]):
        name = entry["name"]
        path = dirs[name]
        figures = paper_bundle_format.figure_files(path)
        tables = paper_bundle_format.table_files(path)
        exhibits = sorted(entry["exhibits"], key=lambda e: e["label"])
        # Optional here where the article's is required: a supplement that is
        # a run of data tables prints no prose. Absent is None, never "", so a
        # caller reads "printed none" as a missing thing rather than as an
        # empty one it has to test for.
        text_path = path / "text.md"
        supplements[name] = Supplement(
            name=name,
            title=entry["title"],
            text=(text_path.read_text(encoding="utf-8")
                  if text_path.is_file() else None),
            figures=figures,
            figure_bytes=read_crops(figures),
            tables=tables,
            table_text=read_transcriptions(tables),
            exhibits={e["label"]: e["caption"] for e in exhibits},
            exhibit_notes={e["label"]: e["notes"] for e in exhibits
                           if "notes" in e},
        )
    return {name: supplements[name] for name in sorted(supplements)}


def load_bundle(path):
    """Load and return a `PaperBundle`. Raises `BundleError` on any problem.

    The format's own validator runs first and in full, so the raised error
    lists every problem with the directory rather than the first one hit,
    and the loading below can read what validation has already established.
    """
    root = Path(path)
    problems = paper_bundle_format.validate_bundle(root)
    if problems:
        raise BundleError(problems, path=root)
    bundle = _assemble(root)
    problems = consumer_problems(bundle)
    if problems:
        raise BundleError(problems, path=root)
    return bundle


def bundle_problems(path):
    """Every problem with a directory, each labelled by which side found it.

    `("format", …)` for the paper bundle format's own rules, which are
    alteksto's and every consumer's; `("meltiro", …)` for the three this
    pipeline adds (see `consumer_problems`). One pass: the format's validator
    runs once, here, and the bundle is assembled once for this consumer's
    checks.

    A directory the format rejects cannot be read far enough to ask anything
    else of it, so its problems come back alone — the caller says so rather
    than implying this pipeline had no complaints.
    """
    root = Path(path)
    problems = paper_bundle_format.validate_bundle(root)
    if problems:
        return [("format", problem) for problem in problems]
    return [("meltiro", problem)
            for problem in consumer_problems(_assemble(root))]


def _assemble(root):
    """Build the `PaperBundle` for a directory the format has accepted."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    text = (root / "text.md").read_text(encoding="utf-8")

    # Which files under `figures/` are exhibits, and what each is called, is
    # the format's answer and not a reading of the directory taken here: a
    # second reading could disagree with the one validation ran and put a
    # label in front of a model that no check ever saw.
    figures = paper_bundle_format.figure_files(root)
    # And which are transcriptions, on the same terms and for the same
    # reason. Unlike `figures/`, a label absent here is not a defect: a
    # bundle may transcribe all, some or none of its exhibits.
    tables = paper_bundle_format.table_files(root)
    # Validation has already established that these are exactly the labels
    # the manifest declares, so sorting both by label keeps them in lockstep.
    declared = sorted(manifest["exhibits"], key=lambda e: e["label"])
    exhibits = {e["label"]: e["caption"] for e in declared}
    exhibit_notes = {e["label"]: e["notes"] for e in declared if "notes" in e}

    return PaperBundle(
        supplements=_load_supplements(root),
        root=root,
        manifest=manifest,
        study_id=manifest["id"],
        title=manifest["title"],
        doi=manifest.get("doi"),
        summary=manifest.get("summary"),
        text=text,
        figures=figures,
        figure_bytes=read_crops(figures),
        exhibits=exhibits,
        exhibit_notes=exhibit_notes,
        tables=tables,
        table_text=read_transcriptions(tables),
    )


def read_crops(figures):
    """Every crop in one `label -> path` map, as `label -> bytes`.

    The one read of a crop. It happens at load, for the article and for each
    supplement alike, so the image a role is sent, the image the checker
    attaches again for a citation, the digest the session records and the
    digest `figures_fp` carries are all one file's content read once. Keys
    and order are the map's, so a caller iterating it walks the crops in the
    order they attach.
    """
    return {label: Path(path).read_bytes()
            for label, path in figures.items()}


def read_transcriptions(tables):
    """Every transcription in one `label -> path` map, as `label -> text`.

    The one read of a transcription, at load, for the article and each
    supplement alike, through the one reader below. Keys and order are the
    map's.
    """
    return {label: read_transcription(path)
            for label, path in tables.items()}


def read_transcription(path):
    """An exhibit's content as text, as a role is shown it.

    Stripped, because the surrounding whitespace of a file is not part of a
    table and no role can observe it: hashing the file's raw bytes instead
    would move the paper's identity, and refuse a resume, for a change no role
    could see.

    Called once per file, at load, through `read_transcriptions`. The string
    it returns is carried on the bundle (`PaperBundle.table_text`) and every
    consumer takes it from there, so the table a message shows, the table the
    checker is handed again, the table the loader's refusal inspects and the
    table `tables_fp` digests are one reading of one file.
    """
    return Path(path).read_text(encoding="utf-8").strip()


def normalise_label(label):
    """The key every consumer here looks an exhibit up by.

    A model writes a label as it reads it, so a citation is matched with
    surrounding whitespace dropped and case ignored. One definition, because
    the dispatcher validating `<img>`, the maps a message is built from and
    the checker resolving a citation have to agree on what a label IS; two
    would let a citation validate against one map and miss in another.
    """
    return str(label).strip().lower()


def consumer_problems(bundle):
    """Every problem THIS consumer has with a bundle the format accepts.

    The format's rules are alteksto's and are checked there. These three are
    meltiro's own, and each is a case where a bundle alteksto calls valid
    cannot be run here without misinforming a role:

      - two labels that differ only in case or surrounding whitespace. The
        format holds one label to one exhibit and compares labels as written;
        this consumer looks them up normalised (see `normalise_label`), and
        under that key the two are one. What follows is silent: the maps
        collapse, and one crop arrives under the other's caption, footnote and
        transcription, while the label set a citation is validated against
        holds a single entry for both. Refused here rather than worked around,
        because there is no reading of a collapsed pair that is faithful to
        the bundle. Checked over the crops, which is one pass over one
        source: the format binds every `figures/*.png` stem to a declared
        exhibit and every declared exhibit to a stem, and every
        `tables/*.html` stem to a declared exhibit — alteksto rules this
        check DEPENDS on rather than merely observes, so a change to any of
        them belongs with a change here.
      - a supplement's title of more than one line. It is printed INSIDE the
        line that opens the supplement's section rather than between two
        lines, so a break in it makes two lines of that one, the second
        ending in the suffix the builder appends (see
        `framing.interpolates_text`).
      - text that spells one of the lines this engine writes around a paper
        (see `meltiro.framing`). A forged delimiter moves a boundary a role
        has nothing else to check. The sources are `text.md`; `manifest.json`'s
        title, summary and doi, and its caption and printed footnote for each
        exhibit; each `tables/*.html` transcription; and, for every
        supplement, its declared title, its `text.md`, its caption and printed
        footnote for each exhibit, and each of its transcriptions.

    Two things a bundle carries are not covered here, and neither is an
    oversight. The checker's per-field scaffold delimits with `## ` headings,
    a second vocabulary this module does not model. And what a model writes is
    framed by escaping rather than by refusal, because it arrives after any
    bundle check could run (see `prompt_builder`'s review-output block).

    A bundle's `study_id`, its exhibit labels and its supplement names are
    interpolated into these lines unchecked, because alteksto holds all three
    to `^[A-Za-z0-9._-]+$` (`_ID_PATTERN`/`_LABEL_PATTERN` in its `bundle.py`,
    checked against the installed 0.3.0) and no delimiter character is in that
    set. That is a rule this DEPENDS on rather than merely observes: a change
    to the characters those names may hold belongs with a change here.

    Returns a list of problem strings, empty when there are none, on
    `alteksto.bundle.validate_bundle`'s terms — every problem, not the first.
    """
    problems = []

    by_key = {}
    for label in bundle.all_figures():
        by_key.setdefault(normalise_label(label), set()).add(label)
    for key, labels in sorted(by_key.items()):
        if len(labels) > 1:
            named = ", ".join(repr(label) for label in sorted(labels))
            problems.append(
                f"exhibit labels {named} differ only in case or spacing, and "
                f"this pipeline resolves a citation by the normalised label "
                f"{key!r}, so one exhibit's crop would arrive under the "
                f"other's caption. Rename one of them.")

    # A supplement's printed title goes INSIDE a line this engine writes, so
    # it has to be one line, by the rule `framing` splits a message into lines
    # with. A title carrying a break becomes two lines, the second ending in
    # the ` ---` the delimiter's own suffix supplies — a forgery the title
    # alone never spells and no check of its text could see.
    for name, supplement in bundle.supplements.items():
        if not framing.interpolates_text(supplement.title):
            problems.append(
                f"supplements.json title for {name!r} is not one line. It is "
                f"printed inside the line that opens the supplement's "
                f"section, so a line break in it moves the boundary the "
                f"section is read by. Keep the title to one line.")

    # `manifest.json`'s own free text belongs on this list for the reason
    # `text.md` does: the title and the summary reach the checker as the
    # study's identity, the summary is the one a run falls back to, and the
    # doi stands in for both where neither is available.
    sources = [("text.md", bundle.text),
               ("manifest.json title", bundle.title),
               ("manifest.json summary", bundle.summary),
               ("manifest.json doi", bundle.doi)]
    for label, caption in sorted(bundle.exhibits.items()):
        sources.append((f"manifest.json caption for {label!r}", caption))
    for label, note in sorted(bundle.exhibit_notes.items()):
        sources.append((f"manifest.json notes for {label!r}", note))
    for label, markup in sorted(bundle.table_text.items()):
        sources.append((f"tables/{label}.html", markup))
    for name, supplement in bundle.supplements.items():
        where = f"supplements/{name}"
        sources.append((f"supplements.json title for {name!r}",
                        supplement.title))
        sources.append((f"{where}/text.md", supplement.text))
        for label, caption in sorted(supplement.exhibits.items()):
            sources.append(
                (f"supplements.json caption for {label!r}", caption))
        for label, note in sorted(supplement.exhibit_notes.items()):
            sources.append((f"supplements.json notes for {label!r}", note))
        for label, markup in sorted(supplement.table_text.items()):
            sources.append((f"{where}/tables/{label}.html", markup))

    for where, text in sources:
        # One problem per SOURCE, naming each distinct line once: a separator
        # repeated through a long text.md would otherwise bury every other
        # problem in the raised error under copies of itself.
        forged = list(dict.fromkeys(framing.forged_lines(text)))
        if forged:
            named = ", ".join(repr(line) for line in forged)
            problems.append(
                f"{where} contains {named}, which this pipeline writes as a "
                f"delimiter around the material it sends a model. Text that "
                f"spells one moves a boundary the model has nothing else to "
                f"check it against. Remove it.")
    return problems

