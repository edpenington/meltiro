"""Build the extractor's and reviewer's system + user messages.

The system message is the LARGE cacheable block: the role's engine prompt
(`meltiro.prompt_partials`), which closes the tag naming the role it briefs,
and then the config bundle's own prompt file for that role, with the rendered
reference lists substituted into both halves. Nothing about the paper is in
it, so one config yields one system message however many studies it extracts.
The field catalogue is NOT in it either; it lives in the tool `input_schema`s,
which are built from the extraction template (see `meltiro.tools`).
The initial user message is also cached: the paper's rendition text (tables
included, as HTML); the picture of every figure and table that has one, each
under its name and printed caption, which is where a role learns what an
`<img>` citation may name — or, where the article has none, the notice that
says so, `NO_EXHIBITS_NOTICE` for a study with no pictures at all and
`NO_ARTICLE_EXHIBITS_NOTICE` where a supplement supplies the only ones; and
then each supplement in a delimited section of its own (`supplement_blocks`),
carrying its text and its pictures on the same terms and a notice in place of
whichever it lacks. Both get
`cache_control: ephemeral` markers so turns 2..N pay the 0.1x cache-read rate
on the bulk of the prompt.

After the first turn the orchestrator only appends `tool_use` /
`tool_result` blocks; those are not cached and grow per turn.

This module owns every piece of engine-authored FRAMING for the extractor
and reviewer roles: the text *meltiro* itself writes around the config
bundle's prompts, as opposed to the prompt files (config) and the paper
(input). That includes the user-block headers and each role's tool re-prompt
(separate texts naming separate tools). Each piece of engine wording lives
here, next to the builders that emit it, so it has a single home. The handover
from the engine's half of a system message to the review's is not among them:
the engine's half closes its own `<extractor>` or `<reviewer>` tag, so the seam
is marked by the prompt file rather than by wording composed around it.

Nothing the reviewer is HANDED names a checker. It is shown the paper, the
exhibits, the supplementary material, and the assembled extraction output, and
nothing else: a challenge is
a per-field note delivered in the tool result of a write the reviewer itself
made, never a preamble to the review and never a report on the extractor's
run. What the reviewer's engine prompt says about that protocol is the
engine's own text (`meltiro.engine_prompts`), and it follows the toggle that
decides whether such a note can arrive at all: the checker running AND
`check_reviewer_edits` on.

Framing is engine text, so it rides in no fingerprint; the run's recorded
`engine_fp` identifies it (see `fingerprint`'s module docstring).
"""

import base64
import hashlib
import json
from pathlib import Path

from meltiro import framing
from meltiro.paper import normalise_label
from meltiro.reference_lists import substitute_reference_placeholders
from meltiro.prompt_partials import (
    EXTRACTOR_SYSTEM,
    REVIEW_SYSTEM,
    compose_engine_prompt,
    config_prompt_preimage,
    engine_override_pairs,
    join_blocks,
    stage_predicates,
    substitute_include_placeholders,
)


def _load_text(path):
    return Path(path).read_text(encoding="utf-8").strip()


def bundle_root_for_prompt(system_prompt_path):
    """The config bundle directory holding `system_prompt_path`.

    Every prompt a bundle owns sits at `<root>/prompts/<name>.md`
    (`config_bundle.load_config_bundle` requires exactly that layout), so the
    root is two levels up. It is used only to locate a `ConfigBundleError`, so
    a caller rendering a prompt from somewhere else still gets a message
    naming what went wrong; only the directory it points at would be off.
    """
    return Path(system_prompt_path).parent.parent


# ---------------------------------------------------------------------------
# Engine-authored framing (extractor + reviewer roles)
# ---------------------------------------------------------------------------

# What a header says about supplementary material, where the message carries
# any. It says a section EXISTS per supplement and nothing about what that
# section holds: a supplement may print no prose, supply no exhibits, or
# neither, and the section itself states which (see the three notices below).
# A header promising every supplement "its own prose and exhibits" describes a
# message that is not there, two blocks above the notice saying so.
SUPPLEMENTS_CLAUSE = (
    " Supplementary material follows the paper, each supplement in a section "
    "of its own.")

# The standard both headers close on: presence is a fact about the MESSAGE, so
# the message states it rather than leaving a role to read a gap.
ABSENCE_IS_STATED = (
    " Where something is not attached, the message says so in its place.")


def _extractor_header(study_id, supplements=None):
    """The extractor's opening framing line."""
    return (
        f"Extract study {study_id}. The full text follows, tables included, "
        "and the picture of every figure and table that has one is attached "
        "below."
        + (SUPPLEMENTS_CLAUSE if supplements else "")
        + ABSENCE_IS_STATED
    )


# The nudge a tool-free extractor turn is answered with. It names
# `record_initial_check` FIRST, because that is the first move the workflow
# demands and the one the dispatcher gates everything else behind: a model
# re-prompted toward `update_study` before the initial check has landed is
# being pointed at a call that will be refused, and the turn after it is
# another tool-free turn against the same bound.
EXTRACTOR_TOOL_REPROMPT = (
    "You must call a tool to make progress. If you have not yet called "
    "record_initial_check, call it now: the dispatcher refuses every "
    "extraction call until it lands. Otherwise use update_study / add_record "
    "to extract, or mark_complete when you believe the extraction output is "
    "done."
)

# The reviewer's own tool re-prompt, sent when a review turn returns text
# and no tool call. Names the reviewer's tools rather than the extractor's
# (the read-only view tools are the reviewer's to use), so it is a second
# piece of framing, not a reuse of the first.
REVIEW_TOOL_REPROMPT = (
    "You must call a tool to make progress. Use the view tools "
    "to inspect the extraction output, update_study / "
    "update_record / add_record / remove_record to revise it, "
    "or mark_complete when you are satisfied with it."
)

# Stand-in text for an assistant turn that carried neither text nor a tool
# call (for example a thinking-only truncation). The API rejects an empty
# assistant message, and omitting the turn entirely would land the re-prompt
# as a second consecutive user message; a placeholder keeps user/assistant
# alternation intact both live and on replay. It goes into the conversation
# as an assistant turn, so the model re-reads it on every subsequent request:
# framing like any other.
EMPTY_ASSISTANT_PLACEHOLDER = "(the model returned no text or tool call.)"


# Presence is a fact about the MESSAGE, so the message states it where the
# article's pictures would be rather than leaving a role to read a gap.
NO_EXHIBITS_NOTICE = "(no figure or table pictures accompany this study)"
NO_ARTICLE_EXHIBITS_NOTICE = (
    "(the article has no figure or table pictures of its own; the "
    "supplementary material's follow in their own sections)")

# A supplement is its own document, often not reviewed to the article's
# standard, so which document a value was read from is part of the claim. Its
# section is delimited on both sides, and its text wrapped in markers named
# differently from the article's.
supplement_open = framing.supplement_open
supplement_close = framing.supplement_close
SUPPLEMENT_TEXT_OPEN = framing.SUPPLEMENT_TEXT_OPEN
SUPPLEMENT_TEXT_CLOSE = framing.SUPPLEMENT_TEXT_CLOSE

# What stands in a supplement's section where its text or pictures would be.
NO_SUPPLEMENT_TEXT_NOTICE = (
    "(this supplement prints no text; its pictures follow)")
NO_SUPPLEMENT_CONTENT_NOTICE = (
    "(this supplement prints no text and has no pictures)")
NO_SUPPLEMENT_EXHIBITS_NOTICE = (
    "(this supplement has no figure or table pictures)")


def inline_pictures_notice(files):
    """What follows a document's pictures when some sit inside a table's
    cells or a caption: the text names them, and they are not attached."""
    return ("(pictures inside a table or a caption, named in the text as "
            "[image: file], are not attached: " + ", ".join(files) + ")")


def _inline_blocks(files):
    return ([{"type": "text", "text": inline_pictures_notice(files)}]
            if files else [])


def not_converted_notice(source, reason):
    """What stands in the section of a supplement that was not converted:
    it exists, and its content is not in this message."""
    why = f": {reason}" if reason else ""
    return (f"(this supplement is the file {source}, which was not converted"
            f"{why}. Its content is not shown here.)")


def supplement_blocks(supplement, captions=None):
    """The content blocks for one supplement's section of a message.

    `supplement` is a mapping carrying `name`, `title`, `text` (or None),
    `figures`, a list of `(name, image_bytes)` in the order they attach, and
    for an unconverted supplement `converted: False`, `source` and `reason`.
    Its pictures are introduced as the article's are, from the same flat
    caption map: names are unique across the rendition.
    """
    blocks = [{"type": "text",
               "text": supplement_open(supplement["name"],
                                       supplement["title"])}]
    text = supplement.get("text")
    if supplement.get("converted") is False:
        blocks.append({"type": "text", "text": not_converted_notice(
            supplement.get("source"), supplement.get("reason"))})
    elif text:
        blocks.append({
            "type": "text",
            "text": (SUPPLEMENT_TEXT_OPEN + "\n" + text + "\n"
                     + SUPPLEMENT_TEXT_CLOSE),
        })
    elif supplement.get("figures"):
        blocks.append({"type": "text", "text": NO_SUPPLEMENT_TEXT_NOTICE})
    else:
        blocks.append({"type": "text",
                       "text": NO_SUPPLEMENT_CONTENT_NOTICE})
    if text and not supplement.get("figures"):
        blocks.append({"type": "text",
                       "text": NO_SUPPLEMENT_EXHIBITS_NOTICE})

    for label, data in supplement.get("figures") or []:
        blocks.append({"type": "text",
                       "text": image_label_text(label, captions)})
        blocks.append(image_block(data))
    blocks.extend(_inline_blocks(supplement.get("inline_files")))

    blocks.append({"type": "text",
                   "text": supplement_close(supplement["name"])})
    return blocks


def image_block(data):
    """One picture as a content block, the one shape every message carries
    a picture in. The media type is read from the bytes: alteksto supplies
    PNG, JPEG, GIF or WebP (see `Exhibit.image_bytes`)."""
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": image_media_type(data),
            "data": base64.b64encode(data).decode("ascii"),
        },
    }


def image_media_type(data):
    """The media type of PNG, JPEG, GIF or WebP bytes; PNG otherwise."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def image_label_text(label, captions=None):
    """The text block that introduces one attached picture: its name in
    brackets, which is what `<img>name</img>` cites, then the label and
    caption the paper prints, so a role knows which exhibit it is looking
    at. The exhibit's content and footnotes are in the text already.

    `captions` is name -> line, looked up on the normalised key the
    dispatcher matches a citation on.
    """
    caption = (captions or {}).get(normalise_label(label))
    return f"[{label}] {caption}" if caption else f"[{label}]"


def _partials_dir(system_prompt_path):
    return Path(system_prompt_path).parent / "partials"


def _fill_slots(text, system_prompt_path, *, reference_lists,
                max_checks_per_field):
    """Substitute everything the engine puts into a rendered prompt.

    Applied to the engine's half and to the bundle's appended text by the
    same call, so a slot means the same thing whichever half wrote it.

    Two substitutions and no third: the bundle's reference lists, and the
    run's per-field check budget. A system message therefore says nothing
    about a particular paper, which is what makes it identical across every
    study extracted under one config.
    """
    text = substitute_reference_placeholders(
        text, reference_lists,
        path=bundle_root_for_prompt(system_prompt_path))
    return text.replace("{max_checks_per_field}", str(max_checks_per_field))


def render_bundle_prompt_text(system_prompt_path, *, predicates,
                              reference_lists=None, max_checks_per_field=2):
    """Render the config bundle's own prompt file for a role.

    The half a review writes: its prompt file with `{include:NAME}` partials
    expanded, `{reference:NAME}` lists inlined, and the engine's slots filled.
    It is appended after the engine's half on the wire, and it is the
    `prompt` component of that role's config preimage, so the text a model
    reads and the text a fingerprint covers come off one function.
    """
    text = substitute_include_placeholders(
        _load_text(system_prompt_path), _partials_dir(system_prompt_path),
        predicates=predicates)
    return _fill_slots(
        text, system_prompt_path, reference_lists=reference_lists,
        max_checks_per_field=max_checks_per_field)


def _render_engine_half(role, system_prompt_path, *, predicates,
                        reference_lists, max_checks_per_field):
    text = compose_engine_prompt(
        role, _partials_dir(system_prompt_path), predicates=predicates)
    return _fill_slots(
        text, system_prompt_path, reference_lists=reference_lists,
        max_checks_per_field=max_checks_per_field)


def build_system_message(*,
                         system_prompt_path,
                         max_checks_per_field=2,
                         final_review=True,
                         check_reviewer_edits=False,
                         reference_lists=None):
    """Build the extractor's system message text.

    The extractor's engine prompt first, then the config bundle's prompt file
    appended after it. `system_prompt_path` is REQUIRED; it comes from the
    config bundle (`ConfigBundle.extractor_system_path`), and it also locates
    the `partials/` directory both halves resolve against.

    Every `{reference:NAME}` placeholder is substituted with the config
    bundle's rendered reference list; an unresolvable one fails loudly.

    Nothing about the paper reaches here. The pictures the extractor
    may cite are labelled where they arrive, in the user message
    (`build_initial_user_blocks`), so this text is one string for the whole
    config rather than one per study.

    The tool-call cap has no placeholder: `{max_tool_calls}` is not
    substituted, and `load_config_bundle` rejects any prompt that cites it —
    the cap is an operational budget kept out of `prompt_hash` and
    `config_fp` (see `config_bundle`).

    Returns the rendered string. The orchestrator wraps it in a
    cache_control text block before sending.
    """
    predicates = stage_predicates(max_checks_per_field, final_review,
                                  check_reviewer_edits)
    slots = dict(reference_lists=reference_lists,
                 max_checks_per_field=max_checks_per_field)
    return join_blocks(
        _render_engine_half(EXTRACTOR_SYSTEM, system_prompt_path,
                            predicates=predicates, **slots),
        render_bundle_prompt_text(system_prompt_path, predicates=predicates,
                                  **slots),
    )


def build_config_prompt_text(role, *, system_prompt_path,
                             max_checks_per_field, reference_lists,
                             final_review=True,
                             check_reviewer_edits=False):
    """The config-owned identity of one role's prompt, as a canonical string.

    Two components (see `prompt_partials.config_prompt_preimage`): the
    bundle's appended text as it renders, and the bundle's overrides of the
    engine prompts this run composes for `role`.

    Nothing of the paper reaches it, because nothing of the paper reaches a
    system message: two extractions of different papers under one config
    share the value.
    Reference-list CONTENT does reach it, inlined into the bundle's own text:
    editing a list moves it. Values the engine substitutes into text of the
    author's own reach it too — a bundle that writes `{max_checks_per_field}`
    into its prompt hashes the number.

    Engine text reaches it never. Whatever the engine's half says, and
    whatever the engine substitutes into it, is outside the preimage: the
    check budget stated in `extractor_checker_feedback` moves this by exactly
    nothing. That is the boundary, not a gap in it. The budget reaches a run's
    identity on the structure axis instead — `structure_hash`, folded into
    `config_fp` beside this value and into `instrument_fp` — so two runs
    differing only in the budget carry different fingerprints while the prompt
    component they share correctly reports the same authored text.
    """
    predicates = stage_predicates(max_checks_per_field, final_review,
                                  check_reviewer_edits)
    return config_prompt_preimage(
        render_bundle_prompt_text(
            system_prompt_path, predicates=predicates,
            reference_lists=reference_lists,
            max_checks_per_field=max_checks_per_field),
        engine_override_pairs(role, _partials_dir(system_prompt_path),
                              predicates=predicates),
    )


def compute_prompt_config_hash(*, system_prompt_path,
                                max_checks_per_field, reference_lists,
                                final_review=True,
                                check_reviewer_edits=False):
    """Paper-independent hash of the extractor prompt's CONFIG.

    SHA-256 of `build_config_prompt_text` for the extractor role: what the
    config author wrote for this role and nothing else. The tool-call cap
    reaches it never — it has no placeholder in any prompt (see
    `build_system_message`), so raising it and resuming is not refused as
    config drift.

    Used as the `prompt_hash` input to `config_fp`, so a consumer grouping
    runs by that fingerprint groups by config, not by paper.
    """
    text = build_config_prompt_text(
        EXTRACTOR_SYSTEM,
        system_prompt_path=system_prompt_path,
        max_checks_per_field=max_checks_per_field,
        final_review=final_review,
        check_reviewer_edits=check_reviewer_edits,
        reference_lists=reference_lists,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def system_message_blocks(text):
    """Wrap the rendered system text in the canonical cache_control shape."""
    return [
        {
            "type": "text",
            "text": text,
            "cache_control": {"type": "ephemeral"},
        }
    ]


def message_figure_labels(figures, supplements=None):
    """What a message attaches, in order: `(name, document)` pairs,
    `document` None for the article's pictures and the supplement's name for
    a supplement's. The one definition of the order the builders emit image
    blocks in, which the text view, the dry run and the session record read.
    """
    attached = [(label, None) for label, _ in figures]
    for supplement in supplements or []:
        attached += [(label, supplement["name"])
                     for label, _ in supplement.get("figures") or []]
    return attached


def render_message_text(blocks, image_labels):
    """The text-only view of a message, PROJECTED from that message.

    Every text block's text verbatim, in the message's own order, with
    `(image: NAME)` written where each attachment's bytes are. Nothing
    is re-rendered: the strings here are the strings in `blocks`, so a view
    of a message cannot say one thing while the message says another. That is
    the whole reason this takes blocks rather than the material they were
    built from.

    `image_labels` is `message_figure_labels`' sequence for those blocks, and
    is consumed one entry per image block. An `image` block carries the picture's
    bytes and no label, so the label has to come from the sequence that built
    it. What the checks below refuse is a sequence of the wrong LENGTH — more
    image blocks than labels, or labels left over; the spelling and the order
    of the labels are the sequence's own, which is why it has to be the one
    the message was built from. A bare label is accepted too, for a caller
    that has only the names.
    """
    labels = iter([entry[0] if isinstance(entry, tuple) else entry
                   for entry in image_labels])
    parts = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            parts.append(block["text"])
        elif kind == "image":
            label = next(labels, None)
            if label is None:
                raise ValueError(
                    "the message attaches more images than the figure "
                    "sequence has labels, so a text view of it would name "
                    "the wrong picture")
            parts.append(framing.image_placeholder(label))
        else:
            raise ValueError(f"unrenderable content block: {kind!r}")
    left = list(labels)
    if left:
        raise ValueError(
            f"the figure sequence carries labels the message does not "
            f"attach: {left}")
    return "\n\n".join(parts)


def _no_figures_blocks(figures, supplements):
    """What stands where the article's attachments would be, if anything.

    Three cases, and the message states which one it is rather than leaving a
    role to read a gap: the study has no pictures at all, the article
    supplies none while a supplement does, or the article supplies some and
    nothing needs saying.
    """
    if figures:
        return []
    if any(supplement.get("figures") for supplement in supplements or []):
        return [{"type": "text", "text": NO_ARTICLE_EXHIBITS_NOTICE}]
    return [{"type": "text", "text": NO_EXHIBITS_NOTICE}]


def build_initial_user_blocks(study_id, paper_text, figures,
                              image_captions=None, supplements=None,
                              inline_files=()):
    """Build the initial user message content blocks.

    Args:
        study_id: study identifier (used in the header).
        paper_text: the article's rendition text (`Paper.text`).
        figures: list of (name, image_bytes) tuples.
        image_captions: name -> printed label and caption
            (`Paper.all_exhibits`).
        supplements: in the order the package declares them; each a mapping
            as `supplement_blocks` takes it, given a delimited section of its
            own after the article.
        inline_files: the article's pictures inside a table or a caption,
            which are named and not attached.

    Returns a list of content blocks. The LAST block carries
    cache_control: ephemeral so the whole user message caches.

    An empty `figures` gets a notice in their place — `NO_EXHIBITS_NOTICE`,
    or `NO_ARTICLE_EXHIBITS_NOTICE` where a supplement has pictures (see
    `_no_figures_blocks`) — so a role reads what accompanies this study
    either way rather than inferring the absence from a message that simply
    stops.
    """
    blocks = []
    blocks.append({"type": "text",
                   "text": _extractor_header(study_id, supplements)})

    blocks.append({
        "type": "text",
        "text": (framing.PAPER_TEXT_OPEN + "\n" + paper_text
                 + "\n" + framing.PAPER_TEXT_CLOSE),
    })

    blocks.extend(_no_figures_blocks(figures, supplements))

    for label, data in figures:
        blocks.append({"type": "text",
                       "text": image_label_text(label, image_captions)})
        blocks.append(image_block(data))
    blocks.extend(_inline_blocks(inline_files))

    # Inside the cached prefix, so supplementary material is paid for once.
    for supplement in supplements or []:
        blocks.extend(supplement_blocks(supplement, image_captions))

    # Attach cache_control to the last block; caches the whole user
    # prefix up to and including it.
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks


def build_review_system_message(*,
                                 system_prompt_path,
                                 max_checks_per_field=2,
                                 final_review=True,
                                 check_reviewer_edits=False,
                                 reference_lists=None):
    """Build the FINAL REVIEW system message text.

    The reviewer's engine prompt first, then the config bundle's review
    prompt file appended after it. `system_prompt_path` is REQUIRED; it comes
    from the config bundle (`ConfigBundle.review_system_path`).

    The reviewer's engine prompt is its own: it frames the model as the reader
    of an already-completed extraction, where the extractor's frames the
    writer of one. Its pictures arrive named in the user message
    exactly as the extractor's did (`build_review_user_blocks`); the field
    catalogue reaches it through the tool `input_schema`s, as it does the
    extractor. `{reference:NAME}` placeholders are substituted; the tool-call
    cap placeholders are rejected at config-load time (see
    `build_system_message`).
    """
    predicates = stage_predicates(max_checks_per_field, final_review,
                                  check_reviewer_edits)
    slots = dict(reference_lists=reference_lists,
                 max_checks_per_field=max_checks_per_field)
    return join_blocks(
        _render_engine_half(REVIEW_SYSTEM, system_prompt_path,
                            predicates=predicates, **slots),
        render_bundle_prompt_text(system_prompt_path, predicates=predicates,
                                  **slots),
    )


def build_review_user_blocks(study_id, paper_text, figures,
                             extraction_record_dict, image_captions=None,
                             supplements=None, inline_files=()):
    """Build the user content blocks for the final-review pass.

    The reviewer sees what the extractor saw — the paper text, the article's
    pictures under their names and captions, each supplement in a section of
    its own — and then the assembled extraction output as a JSON block,
    framed as "review and confirm or revise". Last block carries
    cache_control.

    Nothing here reveals that a checker exists: no challenge, no rationale,
    no count of contested cells. The reviewer forms its own view — the
    independent second opinion the stage is for — and telling it which cells
    a narrower model doubted would anchor that view on the checker's. The
    same argument excludes the extractor's own check blocks, stripped by the
    caller (`ExtractionRecord.to_dict(include_checks=False)`): the reviewer
    records its OWN quality check when it concludes. The blocks are on disk
    and in the run record either way; they are withheld from the one stage
    whose value depends on not having seen them.
    """
    blocks = []
    header = (
        f"You are reviewing the assembled extraction output for "
        f"study {study_id}. Read the paper and every exhibit attached to it, "
        f"and decide whether the extraction output is correct and complete."
        + (SUPPLEMENTS_CLAUSE if supplements else "")
        + ABSENCE_IS_STATED
        + f" You have as many turns as you need: the view tools let "
        f"you inspect the extraction output and return their results to you, "
        f"and the editing tools let you revise it. Call `mark_complete` when "
        f"satisfied. Do NOT make stylistic changes; only revise "
        f"where the existing extraction is wrong."
    )
    blocks.append({"type": "text", "text": header})

    blocks.append({
        "type": "text",
        "text": (framing.PAPER_TEXT_OPEN + "\n" + paper_text
                 + "\n" + framing.PAPER_TEXT_CLOSE),
    })

    blocks.extend(_no_figures_blocks(figures, supplements))

    for label, data in figures:
        blocks.append({"type": "text",
                       "text": image_label_text(label, image_captions)})
        blocks.append(image_block(data))
    blocks.extend(_inline_blocks(inline_files))

    # Before the extraction output, so the reviewer has read every document
    # the extractor was given by the time it is shown what to review.
    for supplement in supplements or []:
        blocks.extend(supplement_blocks(supplement, image_captions))

    extraction_record_text = json.dumps(
        extraction_record_dict, indent=2, ensure_ascii=False)
    # The one delimiter pair whose contents are MODEL output rather than
    # paper text, so the loader's refusal cannot cover it. `json.dumps`
    # escapes every C0 control, which is why a forged close line cannot occupy
    # a line of its own; what it leaves is the three separators
    # `framing.LINE_SEPARATORS_UNESCAPED` names, and `splitlines` breaks on
    # each of them. Escaped here by the one rule that knows which they are, in
    # the block that frames the output, so a value a model writes cannot end
    # the block it sits in.
    extraction_record_text = framing.escape_line_separators(
        extraction_record_text)
    blocks.append({
        "type": "text",
        "text": (
            framing.REVIEW_OUTPUT_OPEN + "\n"
            + extraction_record_text
            + "\n" + framing.REVIEW_OUTPUT_CLOSE + "\n\n"
            "If the extraction output is correct, call `mark_complete`. "
            "If it needs revisions, call `update_study` "
            "/ `update_record` / `add_record` / "
            "`remove_record` first, then `mark_complete`. The review ends only "
            "when you call a terminating tool, so call `mark_complete` once "
            "you are satisfied."
        ),
    })

    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks
