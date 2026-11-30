"""The lines this engine writes around a paper, and how to spot a forgery.

A message is one flat sequence of text. The paper's prose, a supplement's
prose, an exhibit's caption and its content as text all arrive inside it, and
what tells a role where one ends and the next begins is a line this engine
writes: `--- PAPER TEXT ---`, `--- SUPPLEMENT supplement_a: … ---`, and the
closing lines that match them. A role has nothing else to go on. There is no
structure under the text that says which document a passage came from — the
line IS the structure.

So a bundle whose own text contains one of those lines can move the boundary.
A supplement titled with a newline and a closing line puts its prose and its
crops outside every section, where they read as the article's; a transcription
whose cell carries `--- END PAPER TEXT ---` ends the paper early. Neither is
exotic: a title and a caption are free text in the declaration, and a
transcription is a model's reading of a page. alteksto validates that a
transcription is a table and that a title is a string — CHECKED against the
installed release's `alteksto/bundle.py` (`_TABLE_ELEMENTS`, and the manifest
field contract `_MANIFEST_FIELDS`) — which is its business; what a string may
not spell is this consumer's business, because the vocabulary being forged is
this consumer's own.

This module is the one place that vocabulary is written down, so the check and
the messages cannot disagree about what a delimiter is, and one place where
"a line" is decided: `str.splitlines()` is what splits a message into lines,
so it is what every rule here is expressed in terms of. It imports the
standard library only, so the loader can refuse a bundle without pulling in
the prompt stack.
"""

import re
import unicodedata

# The article's prose, delimited so a role can tell where the paper stops
# without inferring it from a change of subject.
PAPER_TEXT_OPEN = "--- PAPER TEXT ---"
PAPER_TEXT_CLOSE = "--- END PAPER TEXT ---"

# A supplement's prose, inside that supplement's section. Named differently
# from the article's so a role reading a quote back can tell which of the two
# it came out of.
SUPPLEMENT_TEXT_OPEN = "--- SUPPLEMENT TEXT ---"
SUPPLEMENT_TEXT_CLOSE = "--- END SUPPLEMENT TEXT ---"

# The assembled extraction output, which only the reviewer is shown.
REVIEW_OUTPUT_OPEN = "--- ASSEMBLED EXTRACTION OUTPUT (to review) ---"
REVIEW_OUTPUT_CLOSE = "--- END EXTRACTION OUTPUT ---"

FIXED_LINES = (
    PAPER_TEXT_OPEN,
    PAPER_TEXT_CLOSE,
    SUPPLEMENT_TEXT_OPEN,
    SUPPLEMENT_TEXT_CLOSE,
    REVIEW_OUTPUT_OPEN,
    REVIEW_OUTPUT_CLOSE,
)

# The two lines that carry a name are matched by shape rather than by string,
# and the shape is written in the BARE form every rule here is matched on (see
# `_bare`): no spacing, no invisible characters, one letter case. So neither
# pattern spells `\s` — the spacing is already gone by the time they run.
#
# The name in both is the supplement's, which alteksto holds to
# `^[A-Za-z0-9._-]+$` (`_LABEL_PATTERN` in its `bundle.py`, checked against the
# installed 0.3.0). These shapes DEPEND on that rule rather than merely
# observe it: it is what lets a pattern read `--- SUPPLEMENT a: T ---` as the
# line that opens a section and a heading like `--- SUPPLEMENTARY MATERIAL ---`
# as prose, so a change to the characters a name may hold belongs with a
# change here.
SUPPLEMENT_SECTION = re.compile(
    r"^---(?:supplement[a-z0-9._-]+:.*|endsupplement[a-z0-9._-]+)---$")

# What a written report puts where a crop's bytes are (see
# `image_placeholder`). Not sent to a model — a role receives the image
# itself — but a transcription that spells this line makes the report name a
# crop the message never attached, and the report is read as the record of
# what was sent. Bare form again, and it names the label and the `.png` the
# placeholder is built from, so `(image: see Fig 3)` is a sentence rather than
# a placeholder.
IMAGE_PLACEHOLDER = re.compile(r"^\(image:[a-z0-9._-]+\.png\)$")

# The line breaks `str.splitlines()` makes that `json.dumps` writes through as
# themselves; every other separator it splits on is a C0 control, which the
# dump escapes. Named here, once, because a JSON document put inside a pair of
# delimiters is framed by lines like everything else, and this is exactly what
# has to be escaped there for the block to hold (see
# `escape_line_separators`).
LINE_SEPARATORS_UNESCAPED = ("\u0085", "\u2028", "\u2029")


def image_placeholder(label):
    """The line a text view of a message writes where `label`'s bytes are."""
    return f"(image: {label}.png)"


def escape_line_separators(text):
    r"""`text` with every line break a JSON dump leaves in it spelt `\uXXXX`.

    For a JSON document that goes INSIDE a pair of delimiters. The dump's own
    escaping ends a line at every C0 control, and `LINE_SEPARATORS_UNESCAPED`
    is what it leaves, so a value carrying one of those would open a line of
    the block it sits in. The escape written here is the one JSON spells the
    same character with, so the document a reader parses is the same document.
    """
    for separator in LINE_SEPARATORS_UNESCAPED:
        text = text.replace(separator, f"\\u{ord(separator):04x}")
    return text


def _bare(line):
    """A line reduced to what a role reads it AS, for comparing shapes.

    Three things go, each of them a way of spelling a delimiter that a
    comparison of the exact string misses:

      - every whitespace character, so `---END PAPER TEXT---` and
        `--- END  PAPER TEXT ---` compare equal to the delimiter itself;
      - every character of Unicode category `Cf`, the format controls that
        print nothing — zero-width space, word joiner, soft hyphen,
        byte-order mark — and that a role's eye passes over;
      - letter case, by casefolding.

    What is left is a shape. A line of prose reaches a delimiter's shape only
    by naming what that delimiter names, in its order, with nothing else on
    the line.
    """
    printed = "".join(ch for ch in line if unicodedata.category(ch) != "Cf")
    return "".join(printed.split()).casefold()


_BARE_FIXED = frozenset(_bare(line) for line in FIXED_LINES)


def interpolates_text(text):
    """Whether `text` can be put INSIDE a line this engine writes.

    A delimiter is one line, and `supplement_open` builds one by wrapping a
    title: `--- SUPPLEMENT {name}: {title} ---`. So a title carrying a line
    break becomes two lines, the second ending in the ` ---` the builder
    appends — which is how a title spelling the delimiter MINUS its trailing
    dashes becomes a complete delimiter that no check of the title's own text
    could ever see. Text that goes inside a line has to be one line.

    One line by the rule `forged_lines` splits by, because there is one rule:
    the text comes back from `str.splitlines()` unchanged, so it holds no
    separator that split breaks on and no terminator that would leave a second
    line behind it. An empty text passes \u2014 it opens no line at all.
    """
    text = str(text)
    return not text or text.splitlines() == [text]


def forged_lines(text):
    """Every line of `text` that spells one of this engine's own framing
    lines, in the order they appear.

    A line is what `str.splitlines()` makes one, which is the rule
    `interpolates_text` holds an interpolated string to and the rule a message
    is read by. Each line is matched in its bare form (see `_bare`), because
    none of the spacing, the invisible characters or the letter case of a line
    changes what a role reads as a boundary; it is REPORTED as the source
    spells it, minus its surrounding whitespace, so an operator can find it. A
    line of bare dashes is NOT a forgery: a thematic break is ordinary
    markdown and every delimiter here names what it delimits.
    """
    if not text:
        return []
    forged = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        bare = _bare(stripped)
        if (bare in _BARE_FIXED
                or SUPPLEMENT_SECTION.match(bare)
                or IMAGE_PLACEHOLDER.match(bare)):
            forged.append(stripped)
    return forged
