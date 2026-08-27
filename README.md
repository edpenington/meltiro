# meltiro

[![CI](https://github.com/edpenington/meltiro/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/edpenington/meltiro/actions/workflows/ci.yml)

*meltiro* is a pipeline for LLM-assisted data extraction and quality assessment
in systematic reviews and other evidence synthesis. It runs per study, through
a CLI. It is built to make the extraction process transparent and reproducible
— every run is deterministically fingerprinted — and to limit hallucination by
linking extracted values to a figure, table or verbatim quote from the study,
wherever that is feasible.

LLM-assisted extraction is a powerful tool but continues to have severe
limitations. Using *meltiro* well means careful design, calibration and
refinement of the extraction template and prompts, and human confirmation of
every extracted field.

## What it does, and what it does not

**It takes** a *config bundle* (extraction template, prompts, reference lists,
pipeline settings) and a *paper bundle* (clean full text, cropped tables and
figures and their content as text, any supplementary material, a manifest),
and **returns** a validated extraction in which every
field carries its evidence (if applicable), plus a deterministic record of how
the run went. The extraction output can contain both study-level fields (e.g.
authors, aim, conclusion) and a specified record type which may be extracted more
than once per study (e.g. prevalence estimates, treatment effects), each with
its own set of fields (subgroups, controls, etc.). Currently only one record
type is permitted per run.

**It does not** fetch or convert papers, crop figures, judge whether a crop is
good, or replace human verification. Producing the paper bundle is
[alteksto](https://github.com/edpenington/alteksto)'s job: it owns the format,
converts a paper PDF to it, and validates the result. It does not guarantee
that the same fingerprint yields the same output: a fingerprint pins a run's
*inputs*, never its outputs.

## How it works

**Validation is deterministic** and is applied at each stage. Every
value an LLM proposes for a field is checked against the extraction template by
code: right type, within any declared reference list, evidence present and
actually found in the source text where the template requires it. Validation is
per field, so the fields that pass are written and only the failures come back
— with an informative message — to the model that wrote them. The one thing a
model writes that is not a field value is the reserved `notes` on a study or a
record, commentary that is never validated (see [Outputs](#outputs)).

The template determines which fields require evidence. A field marked 
`evidence: required` holding a non-null value is rejected — and handed 
back to the model with the reason — unless it carries at least one `<q>` 
quotation located verbatim in `text.md`, or an `<img>` reference to a cropped 
exhibit the paper bundle supplies. Three cases sit outside that guarantee:

- `evidence: optional` fields, for judgements the paper does not state, accept
  a non-null value with no evidence at all. How many a review has is a property
  of the template its author writes.
- A null value never demands evidence, whatever the field is marked; an
  evidence string on one is a free-text explanation of the absence.
- An `<img>` reference is checked only for its label resolving to a crop the
  bundle declared and supplied. **Nothing reads the image.** A crop that clips
  its header row, or catches the wrong table, satisfies `evidence: required`
  for any value whatever. Whether the exhibit supports the extracted value
  is only judged by the checker LLM. Where the bundle supplies the exhibit's
  content as text, the transcription is shown to every role beside the crop
  and makes a cell legible, and the citation is still checked for nothing but
  the label. A value read from a table is a value no deterministic check has
  verified.

The two self-assessment blocks, `initial_check` and `quality_check`, are the
roles' reports on how the run went rather than claims about the paper, so they
sit outside the evidence contract entirely and carry none.

There are three agent roles. They are deliberately uncorrelated: each has its
own prompt and its own context, and they may be assigned different models
(`pipeline.yaml` sets one per role).

1. **Extractor** (once per paper) — an agentic loop with the paper bundle in
   context and ten tools. It must open with `record_initial_check`, its report
   on the material it was handed. It then fills a validated extraction output
   with `update_study`, `add_record`, `update_record` and `remove_record`. It
   can read back what it has already written with the `view_*` tools. It has
   two exits: `mark_complete`, declaring the run finished and reporting on how
   it went; and `abandon_extraction`, for when it judges that no honest
   extraction can be produced from the provided inputs

2. **Checker** (per field submission) — an agent with a deliberately narrow
   context, who can only return a single verdict: whether the evidence provided
   supports the value suggested (`ok`) or not (`challenge`). Any field written
   with a non-null value and an evidence string is sent to the checker, whether
   or not the field requires evidence. The Checker sees the field definition, a
   short identity context for the paper (and the record, if it's a record-level
   field), the extracted value, the recorded evidence — a quote with the paper
   text around it, or for an `<img>` citation the crop itself with its printed
   footnote and its content as text where the bundle carries them — and the
   extractor's note on the field where it wrote one, and is asked only whether
   the evidence supports the value. A
   challenge is advisory and returns in the same tool result as any validation
   errors, so the Extractor can revise or overrule it from its broader
   context. Each field can be checked at most `max_checks_per_field` times
   (default 2).

3. **Reviewer** (once per paper) — a second agentic loop with a fresh context,
   the completed extraction, and its own prompt. Its catalogue is the
   Extractor's minus `record_initial_check`. Its edits pass through the same
   validation, and are themselves checked only when `check_reviewer_edits:
   true`. It records its own quality check as a required argument of its
   `mark_complete`, stored under its own role key beside the Extractor's.

The Checker and Reviewer are each optional per run (`max_checks_per_field: 0`,
`final_review: false`). The structure chosen is recorded in the run record and
folds into the fingerprints.

```mermaid
flowchart TD
    CB["<b>Config bundle</b><br/>template (including reference lists), prompts, pipeline.yaml"]
    PB["<b>Paper bundle</b><br/>text, cropped exhibits and<br/>their content as text, supplements"]

    subgraph APP["meltiro"]
        direction TB
        EX["<b>Extractor</b>"]
        VAL["<b>Validation</b>"]
        CK["<b>Checker</b>"]
        RV["<b>Reviewer</b>"]

        EX -->|"tool call"| VAL
        VAL -->|"errors"| EX
        VAL -->|"valid field citing evidence"| CK
        CK -->|"challenge"| EX
        EX -->|"mark_complete"| RV
        RV -->|"tool call"| VAL
        VAL -->|"errors"| RV
        RV -.->|"if check_reviewer_edits"| CK
    end

    CB --> APP
    PB --> APP

    RV -->|"mark_complete"| OUT["<b>extraction_output.json</b>"]
    APP -.-> DIAG["<b>Diagnostics</b><br/>fingerprints, transcript, field history"]

    classDef llm fill:#ddd6fe,stroke:#6d28d9,color:#1e1b4b
    classDef det fill:#cffafe,stroke:#0e7490,color:#083344
    classDef io fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class EX,CK,RV llm
    class VAL det
    class CB,PB,OUT,DIAG io
```

Purple is an LLM call; blue is deterministic code. The orchestration loop
around them is fixed code: runs are fingerprinted, resumable, and comparable
across configurations.

## Installation

Python 3.11 or newer, on a POSIX system (Linux or macOS). The run log is
appended under an exclusive `flock`, so that two sessions finishing at once
cannot clobber each other's entry, and `fcntl` is POSIX-only. Windows is not
supported and is not tested at this stage.

*meltiro* depends on two sister packages, neither on PyPI yet, so both are
installed first: [alteksto](https://github.com/edpenington/alteksto), which
owns the paper bundle format and is where a bundle is produced, and
[direktoro](https://github.com/edpenington/direktoro), the shared provider
layer that owns the model registry and the adapters.

```bash
git clone https://github.com/edpenington/meltiro
cd meltiro
python3 -m venv .venv
.venv/bin/pip install -r requirements/sisters.txt
.venv/bin/pip install -e ".[dev]"
```

`requirements/sisters.txt` names both sisters by release tag: the releases this
tree is tested against. The floors in `pyproject.toml` are what a consumer
installing *meltiro* needs, and the suite holds each floor to the pinned
release, so the two files move together.

Verify with the test suite, which needs no API key and makes no network call (a
guard in `tests/conftest.py` enforces that rather than leaving it to chance):

```bash
.venv/bin/python -m pytest tests/ -q
```

**Quick start.** Render the whole instrument against the synthetic fixtures
without spending anything:

```bash
.venv/bin/meltiro extract \
  --config tests/fixtures/config_synthetic \
  --paper tests/fixtures/bundle_minimal \
  --dry-run
```

A dry run makes no API call, needs no key, and creates no session. It loads and
validates both bundles and prints both halves of the conversation the
extractor and the reviewer would each be opened with: the system message, and
the user message itself — the paper's whole text, every supplement in its own
delimited section, and each exhibit under the label a role must cite with its
footnote and its content as text where the bundle carries them. Each is
projected from the message the run would send, so only the crops' bytes are
absent, and each is named where it attaches. The reviewer's carries all of
that too; the assembled extraction output is the one part of it that does not
exist until a run has produced one, and the preview says so where it will sit.
The Checker's half is per field rather than per run, so what the report shows
for it is its system message, its verdict schema, the scaffold, and one
specimen check, below.

Beside them the report prints the tool catalogue, the exhibits attached, and
the fingerprints: the run's own axes and the paper's, so whether a crop, a
transcription or a supplement moved the input's identity is answerable without
paying for the run that would record it. With the Checker on it also prints the
scaffold every per-field check is asked through, and fills it in as a specimen
check for the first field of your template whose evidence is required (or,
where no field requires any, the first a check could reach), so the question a
check puts can be read before one is paid for. Add `--out DIR` to write every
section the report printed to `{out}/{study}/dry_run/` as well, one file per
section; a study supplying no crops gets no exhibit manifest file. The same
command without `--dry-run` calls the providers and needs their keys.

## Usage

```bash
meltiro extract --config CONFIG_DIR --paper BUNDLE_DIR [--paper ...] [--out DIR]
meltiro transcript SESSION_DIR --out FILE
meltiro validate-bundle BUNDLE_DIR [BUNDLE_DIR ...]
meltiro validate --config CONFIG_DIR EXTRACTION_OUTPUT [--paper BUNDLE_DIR]
meltiro fingerprint --config CONFIG_DIR
meltiro render-template --config CONFIG_DIR --view {operational,publication} --out FILE
meltiro --version
```

`--version` takes no subcommand. It prints the release and the `engine_fp` this
installation would record, with where that copy came from and both sister
versions beside it — the provider layer that made the calls and the format
release that admitted the paper, which are the two a `run.json` names — so an
operator holding one can check the engine axis of a run against the code in
front of them without opening Python. A
source checkout prints its commit and whether the package's own files are
clean; an installed copy prints the commit the installer recorded fetching and
says it has no working tree, rather than calling one clean.

`extract` also takes `--dry-run`, per-role model overrides
(`--extractor-model`, `--checker-model`, `--review-model`), cap overrides
(`--max-tool-calls`, `--max-checks-per-field`), `--final-review` /
`--no-final-review`, and `--diagnostics {minimal,standard,full}`.

**Resuming.** Two things pause a run rather than failing it, and both can be
continued: hitting the tool-call cap, and a provider refusing over the account
or the credential rather than the request (an exhausted balance or spend cap, a
key absent, revoked, or not entitled to the model). The second leaves the
extraction untouched and is fixed outside the process, so the session waits
instead of repaying work that succeeded — a run whose extraction had finished
resumes into the reviewer rather than re-extracting. The stage it stopped in
is repeated: a paused review starts a fresh review conversation over the same
extraction, since the reviewer holds no state between segments. A checker call
refused the same way does not pause; it leaves that field unchecked and the
run says so at the end. `--resume
SESSION_DIR` continues a named session, and `--auto-resume` finds the newest
in-progress session whose config still matches. A resume is refused if the
config has drifted, because continuing under a changed instrument would
produce a run no fingerprint describes. It is refused on the paper too: a
session records six axes of the bundle it started against — `text_fp`,
`figures_fp`, `manifest_fp`, `tables_fp`, `supplements_fp`, and `bundle_fp`
folded from those five — and a bundle whose recorded five differ is refused
naming the axes that moved, as is a session that never recorded one, since no
bundle can match a value that was never written. A refused `--auto-resume`
says so and starts a fresh session. The tool-call cap itself is
deliberately in no fingerprint, so raising the cap and resuming is accepted
rather than refused as drift.

`transcript` re-renders a session as one Markdown document. Every run already
writes that document itself whenever it stops; this reads an already-paid run
through a newer renderer, and changes nothing in the session.

`validate` re-checks the stored values in an `extraction_output.json` against
the config, so there is nothing to run it against until an extraction has
completed. Pass `--paper` to quote-check the evidence too.

**Exit codes.** `0` — the run produced a session and an output, including a run
that paused on its cap (`in_progress`) or finished `failed_validation`. `1` —
status `error`, a run paused on a provider-account refusal, an invalid bundle,
or any failure of the read-only subcommands. A provider-account pause is
resumable but still exits nonzero: nothing in the process can clear it, and
every remaining paper in a batch will stop the same way. `2` — a usage error,
or a resume refused: for config drift, for a paper bundle whose axes differ
from the session's, or for an axis the session never recorded.

**Providers and keys.** Transport follows `direktoro`: its registry decides,
per model, which endpoint the call goes to and whether it is called direct or
routed through a gateway — both pinned and fingerprinted — and which
environment variable holds the key, a name that reaches no fingerprint. A run
needs only the keys its enabled roles' models
use, and a missing one is named, with the stage that wanted it, before any
spend.

**Environment.** Beyond those keys, `CHECKER_CONCURRENCY` is the only variable
*meltiro* reads, and it is a fallback for `checker_concurrency` that
`pipeline.yaml` overrides wherever it sets the key. It must be a positive
integer — `0` is refused at startup, and is not how the checker is disabled
(`max_checks_per_field: 0` is). Being operational rather than methodological it
reaches no fingerprint. **Nothing else about a run is settable from the
environment**: every model, decoding parameter and cap comes from the config
bundle or an explicit flag, which is what makes a tagged tree fingerprint
identically under any shell.

## The paper bundle

*meltiro* consumes a directory per paper: the full text as markdown, the
cropped tables and figures, a manifest naming them, and any supplementary
material the paper carries.

```
paper-bundle/
├── manifest.json      # required: identity and the exhibit declaration
├── text.md            # required: the paper's full text as markdown
├── figures/           # optional: one PNG per declared exhibit
│   ├── table_01.png
│   └── figure_02.png
├── tables/            # optional: a table exhibit's content as text
│   └── table_01.html
├── supplements.json   # optional: what supplementary material is carried
└── supplements/       # optional: one directory per supplement
    └── supplement_a/  #   text.md, figures/, tables/ — no manifest of its own
```

**The format belongs to [alteksto](https://github.com/edpenington/alteksto),
and that is where to go to make one.** It specifies the format in
[`docs/bundle.md`](https://github.com/edpenington/alteksto/blob/main/docs/bundle.md),
it validates a bundle against that specification — the format's half of the
verdict `meltiro validate-bundle` prints, and the first thing a run refuses
behind — and it converts a paper PDF into a bundle, agentically and against
the page. Any other tool that produces the same layout can feed *meltiro* just
as well; the specification is what it has to satisfy. Every statement about
alteksto in this document is checked against the release
`requirements/sisters.txt` pins, and a rule this pipeline depends on rather
than merely observes is marked as such where it is used.

**Beyond the format, this pipeline refuses three things** the format accepts,
each because a role would be misinformed by it: two exhibit labels that differ
only in case or spacing, since a citation is resolved by the normalised label
and the two would collapse into one; a supplement title of more than one line,
since it is printed inside the line that opens the supplement's section; and
any bundle string that spells a line the engine writes around the material it
sends a model. The strings read for that last rule are `text.md`; the
manifest's title, summary and DOI and each exhibit's caption and printed
footnote; each `tables/*.html`; and, for every supplement, its declared title,
its `text.md`, each exhibit's caption and footnote, and each of its
transcriptions. The shapes refused are the engine's own: a heading such as
`--- SUPPLEMENT 1 ---` in a paper's text loads, because the line that opens a
section carries the supplement's name followed by a colon, while
`--- END SUPPLEMENT name ---` is refused, because that is the shape that
closes one. `meltiro validate-bundle` prints the format's problems and this
pipeline's, each labelled `[format]` or `[meltiro]` by the side that found it,
and says when the format's problems stopped this pipeline's checks from
running at all.

What the format leaves to you, this pipeline then leans on:

- `id` names the output directory, so it is the handle a study is known by
  through every session, run-log entry and fingerprint here.
- `text.md` is the article's text as the models are shown it, and every `<q>`
  is checked verbatim against it, markdown syntax included; each supplement's
  prose is shown too, in its own section, and no `<q>` resolves against it. A
  converter should keep inline
  emphasis out of running text where it can: a sentence reporting an
  italicised statistic as `*N* = 42` makes `*N* = 42`, not `N = 42`, the string
  the Extractor must quote.
- Each crop's `label` is the token a model cites as `<img>label</img>`, and it
  arrives in the message under that label, the paper's caption for it, and the
  exhibit's own printed footnote where the bundle's declaration records one
  (`manifest.json` for the article's exhibits, `supplements.json` for a
  supplement's). **No check reads the image.** A crop that clips its header
  row, or catches the wrong table, satisfies every check the format makes;
  looking at the crops stays a human job.
  Nor can any check know the paper contains a table nobody cropped — that
  question goes to the Extractor, which reads the paper.
- `tables/<label>.html` is that exhibit's content as text, and it arrives in
  the message beside the crop as the bundle wrote it, less the surrounding
  whitespace of the file. It is the crop's cells made readable: a table's
  numbers are otherwise resolved off pixels, since the format asks `text.md`
  for the paper's prose and puts an exhibit's content here. The markup goes
  through unrendered because it is what carries the structure — a header that
  spans columns, a stub that spans rows — and those are what say which column
  a number belongs to. It changes no citation: the crop is still what the
  exhibit is, so a fact read from either is `<img>label</img>`. A `<q>`
  resolves against `text.md` alone, and nothing under `tables/` is searched
  for one. An exhibit with no file here is the ordinary case and says only
  that the crop is the content.
- Supplementary material is carried as its own document and reaches a run
  that way. Each supplement arrives after the paper in a delimited section of
  its own, opened by a line carrying the title the paper prints for it. Inside
  are its prose, where it printed any, and its own exhibits attached like the
  paper's, where it supplies any; where it lacks one or both, the section says
  so in place. The article's place says, likewise, when the article prints no
  exhibits of its own and only the supplementary material does, or when the
  study supplies none at all. The section is what says which document a value
  was read from: a supplement is often not reviewed to the article's standard
  and can be revised after publication, so that distinction is part of the
  claim. Exhibit labels are unique across the whole bundle — a rule of the
  format this pipeline depends on, not merely observes — so an `<img>`
  citation resolves without knowing which document it names. A
  supplement's prose is **not** the paper text and no `<q>` resolves against
  it — a quote certified verbatim is always a claim about the article, which
  is also why a supplement landing moves neither `text_fp` nor `manifest_fp`.
- `summary` is what the Checker is shown as the paper's short identity. Without
  it the Checker uses the extracted field the template marks `role: summary`,
  and failing that, title plus DOI.

## The config bundle

Everything specific to a review lives in one directory:

```
config-bundle/
├── pipeline.yaml             # models per role, decoding params, caps, structure
├── extraction_template.yaml  # field definitions, the record entity, gates
├── reference/                # named lists the template and prompts can cite
│   └── gauge_list.yaml
└── prompts/
    ├── extractor_system.md
    ├── review_system.md
    ├── checker_system.md
    └── partials/             # optional shared blocks
        └── meltiro/          # optional overrides of engine prompts
```

Prompts may cite a shared block of their own with `{include:NAME}`, or one that
follows a stage with `{include_if:PREDICATE:NAME}` — the block is rendered only
when that stage is enabled for the run, so a prompt never briefs a model on a
stage that will not run. Three predicates are available:

| Predicate | True when |
|---|---|
| `checker` | `max_checks_per_field` is above `0` |
| `review` | `final_review` is on |
| `reviewer_checker` | the Checker is on and `check_reviewer_edits` is on — the pair a check of the Reviewer's own writes needs |

Prompts may also cite a reference list with `{reference:NAME}`.

### Engine prompts

In addition to the context provided as part of a specific review, each agent
receives prompts from the engine that enable their core functionality. These
prompts can be overwritten as part of config.

Each role's system message opens with the engine's prompt for that role, and
your prompt file for that role is appended after it. The engine's prompt wraps
itself in a tag naming the role it briefs — `<extractor>`, `<reviewer>`,
`<checker>` — so closing that tag is what marks the handover to your text, and
a bundle that overrides a role's engine prompt supplies that whole half and
marks it as it pleases. Your file supplies the review: its scope and criteria,
what counts as one record, what each field means. Two of the files below are conditional on the run's structure, and are
left out entirely when their stage is switched off. `checker_user.md` is the
one that is not a system prompt: it is the scaffold each per-field checker
message is rendered from, and the Checker's own system message is `checker.md`.

| File | Role | What it states |
|---|---|---|
| `extractor.md` | Extractor | what the extractor is, how it works the tools, and the conventions for evidence, notes and records |
| `extractor_checker_feedback.md` | Extractor | *conditional, composed into `extractor.md` only when the Checker runs*: how a challenge arrives, and what revising or overruling one costs |
| `checker.md` | Checker | what the checker is, what one field arrives with, and what a verdict says |
| `checker_user.md` | Checker | the scaffold of the per-field message: field, context, evidence, value |
| `reviewer.md` | Reviewer | what the reviewer is, how to read the record it is given, and how the review ends |
| `reviewer_checker_feedback.md` | Reviewer | *conditional, composed into `reviewer.md` only when the Checker runs and `check_reviewer_edits` is on*: the same protocol for a challenge on a field the Reviewer itself wrote |

A review **overrides** a file by shipping `prompts/partials/meltiro/NAME.md`.
Non-empty text replaces that file's text; text that is empty removes it, which
is the only way to keep engine text out of a model's context. Overriding a
role's file replaces the whole of that role's engine half, its conditional file
included — what renders is your text and nothing else. The filename is the
whole of the wiring, so that directory is enumerated at load: a file named for
nothing the engine ships (`extracter.md`, `Extractor.md`, `house_style.md`) is
a load error rather than a file that quietly overrides nothing.

Overriding moves the config fingerprints (`prompts_hash`, `instrument_fp`, and
that role's stage fingerprint), because the text is now yours — an empty
override moves them too, since leaving engine text out is a decision about what
the model is asked. A file you have not overridden rides in `engine_fp`
instead, so an engine release that rewords one leaves every bundle's config
fingerprints exactly where they were.

Every enabled role's model must accept image input. A run whose extractor,
checker or reviewer model does not is refused as `extract` starts, before a
session exists, naming the role, the `pipeline.yaml` key and the flag that can
set it; the guard reads the model's registry entry.

`pipeline.yaml` takes exactly these keys; anything else is a load error.

| Key | Default | |
|---|---|---|
| `extractor_model` | *required* | |
| `checker_model` | required if the checker is on | |
| `review_model` | required if the reviewer is on | |
| `max_checks_per_field` | `2` | `0` disables the Checker |
| `final_review` | `true` | |
| `check_reviewer_edits` | `false` | check the Reviewer's own edits |
| `max_tool_calls` | `100` | per study; pauses, does not fail |
| `max_review_tool_calls` | `30` | |
| `{extractor,review,checker}_decoding` | unset | that role's decoding parameters (below); nothing is inherited between roles |
| `extractor_max_tokens` | *required* | |
| `review_max_tokens` | required if the reviewer is on | |
| `checker_max_tokens` | required if the checker is on | |
| `checker_concurrency` | `10` | |
| `checker_context_chars` | `1000` | paper text either side of a quote |
| `rates` | unset | a USD rate card per role; unnamed roles take the price table's |

A `<role>_decoding` block is a mapping of decoding parameter names to values,
and meltiro reads no name inside it. The block goes whole to direktoro's
`split_decoding_config`, which is the authority on which names are legal and
which of them is what: the sampling controls `temperature`, `top_p` and
`top_k`, and the thinking fields `thinking_mode`, `thinking_effort`,
`thinking_budget_tokens` and `thinking_display`. A parameter that layer gains
is usable from `pipeline.yaml` with no edit here, and a name it does not know
is reported as an error rather than dropped. A key set to null reads as
unspecified, exactly like an absent one, so a bundle may carry a fixed key set
and leave values empty.

```yaml
extractor_decoding:
  thinking_mode: adaptive
  thinking_effort: high
checker_decoding:
  temperature: 0.0
```

A role with no block specifies nothing: each model's own defaults apply, and
the run records that the role pinned none of them.

The whole bundle is validated before anything reaches a provider, in two layers
a library consumer needs to tell apart. `load_config_bundle` checks what the
bundle settles on its own — its files, its keys, and every placeholder in its
prompts — and raises `ConfigBundleError`. The **CLI** checks what only the model
registry and the numeric domains can settle, as `extract` starts and still
before any spend: each enabled role's whole call resolved against the registry,
and every cap and count in range. `Orchestrator.__init__` makes the same
resolution, so a run started from Python is refused on the same terms; the
CLI's gate is what turns the refusal into one line and an exit code.

One thing is reported rather than refused: a sampling control a model declares
it refuses OUTRIGHT is never sent, whatever value the block gives it, so there
is no request that could fail. The run starts, and says on stderr and in
`meta.warnings` that the configured value reaches nothing and moves no
fingerprint — which is the only fact about it that is true, and one no
fingerprint comparison would otherwise reveal.

The split matters because the second layer is not reachable from the library
surface below. A bundle naming a model that does not exist **loads clean**, and
`meltiro fingerprint` prints an `instrument_fp` for it — the instrument is
model-free, so it is a real answer to a different question. Only `meltiro
extract` refuses the bundle. A consumer that validates bundles itself should
run them through the CLI, not through `load_config_bundle` alone.

### Pricing a run

Each role runs its own model, so each role prices its own calls. `rates:` maps a
role to its card:

```yaml
rates:                      # optional, per role; USD per MILLION tokens
  extractor:
    input_per_1m: 5.0
    output_per_1m: 25.0
    cache_read_per_1m: 0.5
    cache_write_per_1m: 6.25
  checker:
    input_per_1m: 1.0
    output_per_1m: 5.0
    cache_read_per_1m: 0.1
    cache_write_per_1m: 1.25
```

All four rates are required together within a card, and `0.0` is a legitimate
rate (a provider with no prompt-cache tier). A role you leave out — `review`,
above — takes its rates from *direktoro*'s dated price table, which records each
vendor's published rate together with the day the vendor's page was read.

Every figure is recorded beside the card that produced it and that card's
provenance: `source` (`operator` or `table`), `as_of` (the reading date, for a
table card) and `table_version` (which table data supplied it). `run.json` and
each `run_log.json` entry carry `cost_usd` and `usage_by_role`, so a reader
multiplies a role's counters by that role's rates and gets the role's figure
back, whatever anything costs by the time they read it. Startup prints one line
per role naming what will price it, before the first call.

**A role with neither a card nor a table entry runs unpriced.** It records its
four token counters — which come from the provider and cannot go stale — and its
`cost_usd` is `null`, and the run's total is `null` with it, because a sum over
the priced roles would read as the whole run. Never `0.0`: an unpriced role was
not a free one, and the CLI and transcript say *not priced* rather than showing
a dollar sign.

A gateway-routed model is priced from the charge the gateway reports on each
response: a fact about what was billed rather than a prediction, so that role
needs no card and is never looked up in the table. A response that carries no
charge is a loud failure for the extractor and the reviewer, whose call stands
alone. For a checker call it is recorded instead — one field's check runs in a
fan-out beside paid siblings, and its verdict is what the run is buying — so
the figure covers the receipts there were and says how many calls it does not,
`run.json` carries `cost_incomplete` and `unreceipted_calls`, and the CLI and
transcript state the total as *at least* that much.

Rates are commercial, not methodological. Two runs differing only in the prices
you typed asked the same models the same questions of the same paper, so a rate
card reaches no fingerprint and such runs compare directly.

## Outputs

```
{--out}/
├── run_log.json                          # one entry per finished session
└── {study id}/sessions/{YYYYmmdd}_{HHMMSS}_{microseconds}_{6 hex}/
    ├── extraction_output.json
    └── diagnostics/
        ├── run.json                      # the run record: fingerprints, counts, spend
        ├── field_history.json
        ├── transcript.md                 # the whole session as one document
        ├── tool_calls.jsonl
        ├── api_calls.jsonl               # --diagnostics full only
        └── instrument/                   # the rendered prompts and tool definitions
```

The session directory name is a UTC start time to the microsecond — the
microseconds are what keep two sessions started in the same second apart —
followed by the first six hex characters of `config_fp`. It is a readable
handle, not an identifier to parse: the full fingerprints are in `run.json`,
which is where a consumer should read them.

`extraction_output.json` carries four keys: `initial_check` and
`quality_check`, each keyed by the role that wrote it; `study`, mapping each
variable to `{value, evidence, notes}`; and `records`, a list of the repeated
entity, each with an engine-assigned `record_id` that is never renumbered and
never reissued.

**One key in `study` and in each record is not a field.** Alongside the
variable envelopes, both carry a reserved bare `notes` key holding a plain
string or `null` — the extractor's commentary on that whole scope, not on any
one variable. A parser that assumes every key of `study` maps to a `{value,
evidence, notes}` envelope hits a string here. It is deliberately outside the
field schema: no template may declare a variable named `notes`, it is never
validated, and the checker never sees it.

`--diagnostics {minimal,standard,full}` chooses how much of the record is kept.
The levels are strict supersets: `minimal` keeps the extraction output,
`run.json`, `field_history.json`, `transcript.md` and `tool_calls.jsonl`;
`standard` adds `instrument/`; `full` adds `api_calls.jsonl`. The invariant is
that nothing a level omits can be needed to resume a session or to regenerate a
derived artefact — with one exception, which is the real cost of `minimal`.
Because `minimal` never captures the instrument, a `minimal` session cannot
re-render the prompts and tool definitions its models actually saw: they were
never written down, and reconstructing them later would be valid only if the
config bundle had not changed since, which nothing in the session records. A
`minimal` session still resumes, and `meltiro transcript` still re-renders its
conversation; only the instrument is gone for good.

**Run statuses.** `complete` — trust it (after your own checking).
`in_progress` — it paused on its tool-call cap or on a provider-account refusal
(`pause_reason` says which); resume it. `failed_validation` — it finished
without a valid extraction; investigate. `error` — it broke; fix and re-run.
When the reviewer is enabled, a run finalises `complete` only on the reviewer's
confirmation; the outcome mappings are exhaustive and default to failure, so
nothing unrecognised can finalise as success.

## Reproducibility and fingerprinting

Every run records fingerprints over its *inputs*. Three stage fingerprints
answer "did this stage's inputs change?": `config_fp` (the extractor),
`checker_fp`, `review_fp`. Each folds in that stage's call identity — model,
provider, endpoint, route, and the decoding parameters actually sent — with
that role's prompt as the config wrote it, its tool definitions, the reference
lists' content and the pipeline's structure toggles. `config_fp` also folds in
the template, and `checker_fp` the checker-visible field catalogue, any
override of the per-field scaffold, and the width and fields of the context
each check is shown. `run_fp` folds the three
together with `engine_fp` into the identity of the whole run-producing
configuration. The checker and the reviewer are optional, and a stage that is
switched off contributes the fixed token `none` in its own fixed position in
`run_fp`'s preimage. So the four on/off combinations of the two produce four
distinct `run_fp` shapes, and a run with a stage disabled can never collide
with one where that stage ran.

Three further fingerprints separate what the stage fingerprints blend, so the
common comparisons are single-axis:

- `instrument_fp` — model-free, covering the config author's instrument plus
  the engine's tool contract (the tool definitions carry the engine's own
  descriptions of what each tool does, and a tool description is part of the
  question). Same instrument on a different model: `instrument_fp` matches and
  a call fingerprint moves.
- `extractor_call_fp` / `checker_call_fp` / `review_call_fp` — one per role:
  which model, and how it is reached.
- `engine_fp` — the engine is two packages, and this names each of them twice:
  by the version it declares, and by a SHA-256 over its own source files
  (*meltiro*'s and direktoro's). Two runs share an `engine_fp` exactly when the
  same source ran, whether from a checkout, a wheel, or a tree with a working
  edit in it. The git commit and the tree's state are recorded beside it: they
  say where the copy came from, the fingerprint says what it was. The tree's
  state is null where there is no tree to read, which is the ordinary case for
  an installed copy.

The suite pins every config fingerprint to a literal, so a change to any
preimage fails loudly and has to be a deliberate, reviewed decision rather
than a silent drift. Pinned only in composition are `engine_fp`, which hashes
the source itself; `run_fp`, which folds `engine_fp` in, so an edit to either
package moves them both; and the six paper axes below, whose values belong to
a bundle rather than to a config. What the literals fix for those is how each
preimage is assembled from fixed inputs, not the value a live run records, and
the tests that say which edit moves which paper axis fix the rest.

`meltiro fingerprint --config DIR` prints a bundle's content identity without
running anything.

The paper is excluded from every fingerprint above: the same config on a
different paper fingerprints identically, which is what makes those a statement
about the question rather than the answer. The paper carries an identity of its
own instead, recorded with the run and folded into nothing:

- `text_fp` — the ARTICLE's `text.md`, hashed as the text a role is shown
  rather than as the file's bytes, so a change no role can see moves nothing.
  Every role is also shown each supplement's prose, which rides in
  `supplements_fp`: the split is what lets a consumer identify the paper by
  the article's own text.
- `figures_fp` — the ARTICLE's cropped figures, as sorted (label,
  content-hash) pairs.
  A paper supplying no crops hashes a fixed token, so "no figures" is a
  recorded fact rather than an absent one.
- `manifest_fp` — `manifest.json` whole, as canonical JSON (keys sorted,
  whitespace dropped), so an edited value moves it and a reformat or a key
  reordering moves nothing.
- `tables_fp` — the ARTICLE's table transcriptions, as sorted (label,
  content-hash) pairs like the crops, each transcription hashed as the text a
  role is shown. A paper transcribing nothing hashes the same fixed token, so
  "no transcriptions" is a recorded fact too.
- `supplements_fp` — the supplementary material, and all of it: each
  supplement's name, printed title, prose, exhibit captions and footnotes,
  crops and transcriptions. Separate from the axes above so that a consumer
  identifying a paper by the article's own text and manifest is untouched
  when a supplement lands, while one reading the whole bundle sees it.
- `bundle_fp` — the five above, folded into one.

Each part moves only for its own input. Edit a line of `text.md` and `text_fp`
and `bundle_fp` move. Swap a crop for a better one and `figures_fp` and
`bundle_fp` move. Re-transcribe one of the article's cells and `tables_fp` and
`bundle_fp` move. Change the manifest's summary and `manifest_fp` and
`bundle_fp` move. Touch anything inside a supplement — its prose, a caption, a
crop, one of its transcriptions, its name — and `supplements_fp` and
`bundle_fp` move, and no article axis does. So `run_fp` says what was asked
and `bundle_fp` says what it was asked of, and either can be compared while
the other varies.

*meltiro*'s own prose — the engine prompts each role opens with, the framing the
engine writes around your prompts, and every tool result and validation error it
returns to a model — is covered by `engine_fp` and by nothing else. No config
fingerprint takes it as a preimage, deliberately, so a consumer can pin those
across releases; and it lives in the package's own files, the modules and
`engine_prompts/*.md`, which is exactly what `engine_fp` hashes. An edit to any
of that wording therefore moves `engine_fp` and every `run_fp` built on it,
whether or not it was ever committed. An engine prompt you have overridden is
your text, not the engine's, and rides in the config fingerprints instead. Runs
from different *meltiro* versions are still compared deliberately, never
assumed equivalent.

## Known limitations

These are properties of the design, not defects awaiting a fix. Anyone relying
on this work should read them.

**It is not always possible to fingerprint inputs.** A fingerprint includes the
parameters actually sent, but some models may reject certain parameters
outright (eg. sampling, temperature). If providers change their
internal regime, the model will behave differently despite no change in
fingerprinting. Truly consistent extraction with LLMs requires control over
the model being run.

**Reasoning prose is not evidence-checked.** Extracted values carry evidence
that is machine-checked verbatim against the paper. Free-text reasoning, such as
quality-assessment rationales, is not. It is prose the model
wrote, and nothing verifies its claims. While these findings can be repeatedly
checked by different models with different context, there are limits to what
can be formally linked to the text.

**A false challenge can destroy a correct value.** The Checker's narrow context
is what makes it uncorrelated with the Extractor, and it is also what lets it
be confidently wrong about a value the whole paper would settle. A challenge
currently reads as authoritative, and an Extractor that over-complies can
overwrite a correctly transcribed value. Careful management of the Extractor
prompt is required to ensure it exercises its best judgement.

**A `## ` heading inside interpolated text reaches the Checker as structure.**
The Checker's per-field message is a scaffold delimited by `## ` headings
(`checker_user.md`), and the paper's summary, the text around a quote, the
extracted value and the extractor's note are interpolated into it as they
stand. The bundle check refuses the `---` lines the engine writes around a
paper and nothing else, so a bundle string or a model-written value that
carries a `## ` line at column 0 is not refused and reaches the Checker as a
heading of its own. See issue #19.

## Use as a library

The pipeline is a CLI; the validation and loading surface is importable, and is
what a downstream consumer should build against:

```python
from meltiro import (
    load_config_bundle, load_bundle, validate_value,
    validate_extraction_output, RUN_STATUSES,
)
```

`import meltiro` succeeds without `direktoro` installed: every name in
`meltiro.__all__` is reachable with the provider layer absent. The model
registry is direktoro's own surface and is imported from there; the CLI does
require it. A consumer wanting a bundle's verdict without loading it calls
`meltiro.bundle.bundle_problems`, which runs the format's validator
(`alteksto.bundle.validate_bundle`) and this pipeline's three refusals and
labels each problem by the side that found it; `load_bundle` refuses behind
both.

**What `--no-deps` buys, exactly.** It is a way to install this wheel *without
the provider layer* — direktoro and the provider SDKs it brings — not a claim
that the package has no dependencies. Three are still needed and pip will not
fetch them for you:

```bash
pip install --no-deps "meltiro @ git+https://github.com/edpenington/meltiro"
pip install "alteksto @ git+https://github.com/edpenington/alteksto"  # needed by
pip install pyyaml                                                    # the import
pip install python-dotenv   # needed by the CLI only; omit for library use
```

Without either of the first two the import itself fails (`meltiro.bundle`
imports `alteksto`, `meltiro.reference_lists` imports `yaml`). alteksto brings
nothing with it: its format contract is standard library only, and the page
stack its own converter needs sits behind an extra. With those two, and with
the whole provider layer and `python-dotenv` absent, every name in `__all__`
resolves and nothing pulls direktoro into `sys.modules`. A
`no-direktoro-import` job in CI installs exactly this way and asserts precisely
that, and asserts off alteksto's own metadata that every requirement it
declares sits behind an extra.

Note the boundary around the bundle loaders. `load_config_bundle` validates
everything a bundle settles on its own, but the model-registry and numeric
checks live in the CLI (see [The config bundle](#the-config-bundle)) — and with
direktoro absent they cannot run at all. A bundle naming a nonexistent model
loads clean here.

## Licence and citation

Apache-2.0 (see `LICENSE`). If you use *meltiro* in academic work, cite it via
`CITATION.cff`.

The repository redistributes no third-party material: every fixture under
`tests/fixtures/` is invented for this suite, including the paper text.

Publishing a *meltiro* transcript publishes the quoted passages of the paper it
read. Transcripts of openly licensed papers can be shared as the licence
allows; for anything else, check before you publish.
