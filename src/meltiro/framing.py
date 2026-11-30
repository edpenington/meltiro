"""The lines this engine writes around a paper, and how to spot a forgery.

A message is one flat sequence of text. The article, each supplement and the
lines introducing each picture arrive inside it, and what tells a role where
one ends and the next begins is a line this engine writes: `--- PAPER TEXT
---`, `--- SUPPLEMENT sup1: … ---`, and the closing lines that match them.
A paper whose own text spells one of those lines could move a boundary, so
the loader refuses it (`paper.consumer_problems`).

This module is the one place that vocabulary is written down, and the one
place "a line" is decided: what `str.splitlines()` makes one. It imports the
standard library only.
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

# The two lines that carry a supplement's name, matched by shape in the
# bare form (see `_bare`). The name is `supN` (see `paper.Supplement`).
SUPPLEMENT_SECTION = re.compile(
    r"^---(?:supplement[a-z0-9._-]+:.*|endsupplement[a-z0-9._-]+)---$")

# What a text view of a message puts where a picture's bytes are (see
# `image_placeholder`). Not sent to a model, but a paper that spells it for
# one of its own pictures would make a recorded prompt name a picture where
# none was attached. Matched with spacing and case free, and only for a name
# the paper's pictures carry, so a credit line `(Image: Shutterstock)` is text.
IMAGE_PLACEHOLDER = re.compile(r"^\(\s*image:\s*([^\s()]+)\s*\)$", re.I)

# The line breaks `str.splitlines()` makes that `json.dumps` writes through as
# themselves; every other separator it splits on is a C0 control, which the
# dump escapes. Named here, once, because a JSON document put inside a pair of
# delimiters is framed by lines like everything else, and this is exactly what
# has to be escaped there for the block to hold (see
# `escape_line_separators`).
LINE_SEPARATORS_UNESCAPED = ("\u0085", "\u2028", "\u2029")


def image_placeholder(label):
    """The line a text view of a message writes where `label`'s bytes are."""
    return f"(image: {label})"


def supplement_open(name, title):
    """The line that opens one supplement's section of a message."""
    return f"--- SUPPLEMENT {name}: {title} ---"


def supplement_close(name):
    """The line that closes it, naming the same supplement."""
    return f"--- END SUPPLEMENT {name} ---"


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


def _printed(line):
    """`line` without the characters that print nothing."""
    return "".join(ch for ch in line if unicodedata.category(ch) != "Cf")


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
    return "".join(_printed(line).split()).casefold()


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


def _names_a_picture(line, picture_names):
    match = IMAGE_PLACEHOLDER.match(_printed(line))
    if not match:
        return False
    wanted = match.group(1).casefold()
    return any(str(name).casefold() == wanted for name in picture_names)


def forged_lines(text, picture_names=()):
    """Every line of `text` that spells one of this engine's own framing
    lines, in the order they appear.

    A line is what `str.splitlines()` makes one, which is the rule
    `interpolates_text` holds an interpolated string to and the rule a message
    is read by. Each line is matched in its bare form (see `_bare`), because
    none of the spacing, the invisible characters or the letter case of a line
    changes what a role reads as a boundary; it is REPORTED as the source
    spells it, minus its surrounding whitespace, so an operator can find it. A
    line of bare dashes is NOT a forgery: a thematic break is ordinary
    markdown and every delimiter here names what it delimits. An image
    placeholder is a forgery only for a name in `picture_names`.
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
                or _names_a_picture(stripped, picture_names)):
            forged.append(stripped)
    return forged
