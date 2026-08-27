"""Shared test configuration.

The pipeline is generic; everything review-specific lives in a config bundle.
Tests point at an explicit bundle under `tests/fixtures/` rather than at any
CWD-relative default, because there are no CWD-relative defaults: the prompt
builders require paths. These constants and fixtures supply them.

This module also installs a network guard (see `_block_network` below) so
the suite's zero-network property is enforced mechanically, not just left
as a consequence of lazy client construction.
"""

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
# The config bundle the engine is exercised against: a wholly invented review
# (made-up gauges, made-up outcomes, no real paper) built to cover every
# template feature the engine supports. It is a fixture, not a worked example,
# which is why it lives here rather than anywhere a reader might mistake it
# for guidance.
CONFIG_DIR = Path(__file__).resolve().parent / "fixtures" / "config_synthetic"


# ---------------------------------------------------------------------------
# Network guard
# ---------------------------------------------------------------------------
# The suite must never touch the network or need an API key: every LLM call
# is stubbed. This guard makes that property fail loudly instead of relying
# on it as an accident of the code path. We patch the connect primitives on
# `socket.socket` (which `socket.create_connection`, httpx, and the Anthropic
# SDK all funnel through), the name-resolution functions (`socket.getaddrinfo`,
# `socket.gethostbyname`, `socket.gethostbyname_ex`), and the connectionless
# UDP `socket.socket.sendto` path, so every route to a non-local destination
# raises. Loopback and AF_UNIX addresses are allowed so anything genuinely
# local still works, though nothing in the suite needs even that today.
#
# A hand-rolled guard is preferred over the pytest-socket dependency: it is a
# dozen lines, keeps the test dependencies at zero third-party packages, and
# raises a message that points straight at this file. pytest-socket would add
# an install for no capability this does not already cover.

_ALLOWED_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", ""})

_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_sendto = socket.socket.sendto
_real_getaddrinfo = socket.getaddrinfo
_real_gethostbyname = socket.gethostbyname
_real_gethostbyname_ex = socket.gethostbyname_ex


def _guarded_resolver(resolver):
    # Block name resolution of non-local hosts: without this, a test reaching
    # for a real hostname performs a real DNS lookup before the connect guard
    # fires, leaking the hostname to the resolver. getaddrinfo, gethostbyname,
    # and gethostbyname_ex all take the host as their first argument.
    def _guard(host, *args, **kwargs):
        if host is None or (isinstance(host, (str, bytes)) and (
                host.decode() if isinstance(host, bytes) else host)
                in _ALLOWED_HOSTS):
            return resolver(host, *args, **kwargs)
        raise RuntimeError(
            "network access is disabled during tests (attempted DNS "
            f"resolution of {host!r}). The suite must never touch the network "
            "or need an API key: stub the client instead. See the network "
            "guard in tests/conftest.py."
        )
    return _guard


def _is_local_address(address):
    # AF_UNIX addresses are str/bytes filesystem paths: always local.
    if isinstance(address, (str, bytes)):
        return True
    # AF_INET / AF_INET6 addresses are (host, port[, ...]) tuples.
    if isinstance(address, tuple) and address:
        return address[0] in _ALLOWED_HOSTS
    return False


def _blocked(operation):
    def _guard(self, address, *args, **kwargs):
        if _is_local_address(address):
            return operation(self, address, *args, **kwargs)
        raise RuntimeError(
            "network access is disabled during tests (attempted connection "
            f"to {address!r}). The suite must never touch the network or need "
            "an API key: stub the client instead. See the network guard in "
            "tests/conftest.py."
        )
    return _guard


def _blocked_sendto(operation):
    # UDP is connectionless: sendto carries the destination directly and never
    # touches connect, so it would bypass the connect guard. sendto(data,
    # address) and sendto(data, flags, address) both put the address last
    # positionally.
    def _guard(self, *args, **kwargs):
        address = args[-1] if args else None
        if address is None or _is_local_address(address):
            return operation(self, *args, **kwargs)
        raise RuntimeError(
            "network access is disabled during tests (attempted datagram send "
            f"to {address!r}). The suite must never touch the network or need "
            "an API key: stub the client instead. See the network guard in "
            "tests/conftest.py."
        )
    return _guard


@pytest.fixture(scope="session", autouse=True)
def _block_network():
    """Fail any test that opens a non-local network connection.

    Session-scoped and autouse so it wraps every test without opt-in. The
    patched primitives are restored afterwards so the guard does not leak
    out of the pytest process.
    """
    socket.socket.connect = _blocked(_real_connect)
    socket.socket.connect_ex = _blocked(_real_connect_ex)
    socket.socket.sendto = _blocked_sendto(_real_sendto)
    socket.getaddrinfo = _guarded_resolver(_real_getaddrinfo)
    socket.gethostbyname = _guarded_resolver(_real_gethostbyname)
    socket.gethostbyname_ex = _guarded_resolver(_real_gethostbyname_ex)
    try:
        yield
    finally:
        socket.socket.connect = _real_connect
        socket.socket.connect_ex = _real_connect_ex
        socket.socket.sendto = _real_sendto
        socket.getaddrinfo = _real_getaddrinfo
        socket.gethostbyname = _real_gethostbyname
        socket.gethostbyname_ex = _real_gethostbyname_ex


# ---------------------------------------------------------------------------
# dotenv guard
# ---------------------------------------------------------------------------
# cli.main() calls load_dotenv(), which reads a developer's real .env into the
# process environment. The suite must never ingest real API keys, so the loader
# is neutralised for every test regardless of what the developer has on disk.
# Patching both the dotenv source and the name cli already imported at module
# load covers either call site.

@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    def _noop(*args, **kwargs):
        return False
    monkeypatch.setattr("meltiro.cli.load_dotenv", _noop)
    monkeypatch.setattr("dotenv.load_dotenv", _noop)


EXTRACTOR_SYSTEM_PATH = CONFIG_DIR / "prompts" / "extractor_system.md"
REVIEW_SYSTEM_PATH = CONFIG_DIR / "prompts" / "review_system.md"
CHECKER_SYSTEM_PATH = CONFIG_DIR / "prompts" / "checker_system.md"
CHECKER_PARTIALS_DIR = CONFIG_DIR / "prompts" / "partials"
TEMPLATE_PATH = CONFIG_DIR / "extraction_template.yaml"
REFERENCE_DIR = CONFIG_DIR / "reference"

# Synthetic paper bundle used by bundle + CLI tests. Entirely invented
# content (see its text.md / manifest.json); no real paper is bundled.
BUNDLE_MINIMAL_DIR = Path(__file__).resolve().parent / "fixtures" / \
    "bundle_minimal"

# Two paper bundles built to exercise the input-handling code against text
# that behaves like a real paper: unicode the engine did not choose, markdown
# tables whose headers carry meaning the cells do not, and a figure. Both are
# invented, like every other fixture here, and are built to a measured
# specification -- line-length distribution and median snap distance included,
# because quote_context's window bound is justified against them.
_FIXTURES = Path(__file__).resolve().parent / "fixtures"
BUNDLE_TABLES_DIR = _FIXTURES / "bundle_tables"    # tables + one figure
BUNDLE_UNICODE_DIR = _FIXTURES / "bundle_unicode"  # unicode-heavy, no figures
# The only fixture shaped the way the format actually specifies an exhibit:
# a sentinel where the table sits in text.md, the content in tables/ beside
# the crop. Its transcription carries the shapes a pipe table cannot — a
# header spanning columns, a stub spanning rows, and cells the source leaves
# empty.
BUNDLE_TRANSCRIBED_DIR = _FIXTURES / "bundle_transcribed"
# The transcribed fixture plus one supplement, which carries its own prose,
# its own crop and its own transcription, and whose exhibit labels are
# prefixed with its name the way the format's convention keeps them apart.
BUNDLE_SUPPLEMENTED_DIR = _FIXTURES / "bundle_supplemented"


@pytest.fixture
def config_dir():
    return CONFIG_DIR


@pytest.fixture
def bundle_minimal_dir():
    return BUNDLE_MINIMAL_DIR


@pytest.fixture
def bundle_tables_dir():
    return BUNDLE_TABLES_DIR


@pytest.fixture
def bundle_unicode_dir():
    return BUNDLE_UNICODE_DIR


@pytest.fixture
def bundle_transcribed_dir():
    return BUNDLE_TRANSCRIBED_DIR


@pytest.fixture
def bundle_supplemented_dir():
    return BUNDLE_SUPPLEMENTED_DIR


@pytest.fixture
def extractor_system_path():
    return EXTRACTOR_SYSTEM_PATH


@pytest.fixture
def review_system_path():
    return REVIEW_SYSTEM_PATH


@pytest.fixture
def checker_system_path():
    return CHECKER_SYSTEM_PATH


@pytest.fixture
def checker_partials_dir():
    """The fixture bundle's `prompts/partials/`.

    Where a checker call looks for a bundle's override of the engine's
    per-field scaffold; this bundle ships none, so the engine's own wording is
    what a test renders.
    """
    return CHECKER_PARTIALS_DIR


def _rendered_user_message(study_id, paper_text, image_labels,
                          image_captions=None, image_notes=None,
                          image_tables=None, supplements=None):
    """The text view of the extractor's opening message, built the way a run
    builds it: assemble the message, then project it.

    Test scaffolding rather than a package function, because there is exactly
    one way the engine produces this text — `render_message_text` over the
    blocks a run sends — and a second implementation that only tests called
    would be a path production never takes.

    `image_labels` are labels; the bytes behind them are irrelevant to a text
    view and are supplied here so the message can be assembled at all.
    """
    from meltiro.prompt_builder import (
        build_initial_user_blocks, message_figure_labels, render_message_text)

    figures = [(label, b"png-bytes") for label in image_labels]
    blocks = build_initial_user_blocks(
        study_id, paper_text, figures, image_captions, image_notes,
        image_tables, supplements)
    return render_message_text(
        blocks, message_figure_labels(figures, supplements))


@pytest.fixture
def rendered_user_message():
    """The helper above, as the fixture these tests take it by."""
    return _rendered_user_message


def _attached_crops(blocks):
    """The crops a message carries: `(label, bytes)` pairs, in the order the
    message attaches them.

    Read OFF THE MESSAGE — the label from the `[label]` block above each image
    block, the bytes from the image block itself — so it is the pairing a role
    makes rather than the one the code that built the message asserts. Derived
    instead from the maps a message was built out of, it would compare
    production with itself, and a run resolving every label to one crop would
    satisfy it.
    """
    import base64

    pairs = []
    for index, block in enumerate(blocks):
        if block.get("type") != "image":
            continue
        above = blocks[index - 1]["text"]
        pairs.append((above[1:above.index("]")],
                      base64.b64decode(block["source"]["data"])))
    return pairs


@pytest.fixture
def attached_crops():
    """The helper above, as the fixture these tests take it by."""
    return _attached_crops


@pytest.fixture
def mixed_case_paper(tmp_path):
    """A bundle whose one exhibit's label is `Table_01`.

    The format admits it: a label is the crop's filename stem, and mixed case
    is a stem like any other. Every consumer here resolves a citation
    normalised (`bundle.normalise_label`), so the case decides only how each
    record SPELLS the label — and two records that spell it differently no
    longer join, while a lookup that compares labels as written stops
    resolving a citation a model wrote in the case it read.

    A different bundle from `test_prompt_builder._mixed_case_bundle`, which
    builds TWO crops whose attachment order and normalised order disagree.
    This one has a single exhibit, so nothing about order can stand in for
    the spelling.
    """
    import json
    import shutil

    paper = tmp_path / "mixed-case"
    shutil.copytree(BUNDLE_MINIMAL_DIR, paper)
    crop = paper / "figures" / "table_01.png"
    crop.rename(crop.with_name("Table_01.png"))

    manifest_path = paper / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for exhibit in manifest["exhibits"]:
        exhibit["label"] = "Table_01"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paper
