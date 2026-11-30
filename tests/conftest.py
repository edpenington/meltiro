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

# Synthetic paper packages, every word and number invented. Each validates
# against alteksto's format; none is a real paper.
_PACKAGES = Path(__file__).resolve().parent / "fixtures" / "packages"
# One table, carried as data and as a picture.
PAPER_MINIMAL_DIR = _PACKAGES / "demo-001"
# Four tables carried as data only, and one figure.
PAPER_TABLES_DIR = _PACKAGES / "syn-flexural"
# Unicode-heavy prose and two data-only tables; no pictures.
PAPER_UNICODE_DIR = _PACKAGES / "syn-degradation"
# A table with spanning headers (data and picture), one converted supplement
# with its own table, and one supplement that was not converted.
PAPER_SUPPLEMENTED_DIR = _PACKAGES / "syn-supplemented"


@pytest.fixture
def config_dir():
    return CONFIG_DIR


@pytest.fixture
def paper_minimal_dir():
    return PAPER_MINIMAL_DIR


@pytest.fixture
def paper_tables_dir():
    return PAPER_TABLES_DIR


@pytest.fixture
def paper_unicode_dir():
    return PAPER_UNICODE_DIR


@pytest.fixture
def paper_supplemented_dir():
    return PAPER_SUPPLEMENTED_DIR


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
                          image_captions=None, supplements=None):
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
        study_id, paper_text, figures, image_captions, supplements)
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


# ---------------------------------------------------------------------------
# Writable and synthetic packages
# ---------------------------------------------------------------------------
# A package's directory is named by its id, so a copy keeps the name.

def _copy_package(src, parent):
    import shutil

    dst = Path(parent) / Path(src).name
    shutil.copytree(src, dst)
    return dst


def _edit_article(package_dir, old, new, document="article.xml"):
    """Replace `old` with `new` once in a package's article (or a supplement
    document, by its path relative to the package). The result must stay
    valid, so `old` should be plain text inside an element."""
    path = Path(package_dir) / document
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{old!r} is not in {document} exactly once"
    path.write_text(text.replace(old, new), encoding="utf-8")


def _edit_sidecar(package_dir, edit):
    """Apply `edit(sidecar_dict)` to a package's package.json."""
    import json

    path = Path(package_dir) / "package.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    edit(sidecar)
    path.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")


# A 1x1 PNG.
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")


def _make_package(parent, pid="syn-made", *, body, title="A made-up study",
                  doi="10.0000/made.1", abstract="An invented abstract.",
                  files=None, supplements=()):
    """A minimal valid package built from a JATS `body` string. `files` maps
    file name -> bytes beside the article. Each supplement is a dict with
    `converts` (file name), `title`, and either `body` (converted) or
    `reason` (not converted); the article must reference each `converts`
    file in a <supplementary-material> itself."""
    import hashlib
    import json

    from lxml import etree

    from alteksto import __version__
    from alteksto.format import jats, package

    def document(xml):
        root = etree.fromstring(xml.encode())
        root.insert(0, jats.processing_meta(jats.table_model(root)))
        return jats.canonical(root.getroottree())

    ns = ('xmlns:xlink="http://www.w3.org/1999/xlink" '
          'xmlns:mml="http://www.w3.org/1998/Math/MathML"')
    abstract_xml = f"<abstract><p>{abstract}</p></abstract>" if abstract else ""
    article = (
        f'<article {ns} article-type="research-article" dtd-version="1.4">'
        f'<front><article-meta><article-id pub-id-type="doi">{doi}'
        f'</article-id><title-group><article-title>{title}</article-title>'
        f'</title-group>{abstract_xml}</article-meta></front>'
        f'<body>{body}</body></article>')
    d = Path(parent) / pid
    d.mkdir(parents=True)
    (d / "article.xml").write_bytes(document(article))
    for name, data in (files or {}).items():
        (d / name).write_bytes(data)
    declared = []
    for number, s in enumerate(supplements, 1):
        source = s.get("source_bytes", b"synthetic supplement")
        (d / s["converts"]).write_bytes(source)
        entry = {"converts": s["converts"], "title": s.get("title"),
                 "source_sha256": hashlib.sha256(source).hexdigest()}
        if "body" in s:
            sub = d / "supplements" / f"supplement-{number}"
            sub.mkdir(parents=True)
            (sub / f"supplement-{number}.xml").write_bytes(document(
                f'<article {ns} article-type="supplementary-material" '
                f'dtd-version="1.4"><front><article-meta/></front>'
                f'<body>{s["body"]}</body></article>'))
            for name, data in (s.get("files") or {}).items():
                (sub / name).write_bytes(data)
            entry.update(converted=True,
                         file=f"supplements/supplement-{number}/"
                              f"supplement-{number}.xml")
        else:
            entry.update(converted=False, reason=s.get("reason", "data"))
        declared.append({k: v for k, v in entry.items() if v is not None})
    sidecar = {
        "id": pid, "profile": "alteksto/1", "alteksto": __version__,
        "generated": "2026-11-30",
        "identity": {"given": {}, "resolved": {"doi": doi},
                     "matched": [], "unchecked": []},
        "source": {"xml": {"provider": "local",
                           "schema": "jats-archiving-1.4",
                           "sha256": "0" * 64}},
        "checks": [], "supplements": declared,
    }
    (d / "package.json").write_text(json.dumps(sidecar, indent=1))
    package.validate(d)
    return d


@pytest.fixture
def copy_package():
    """`copy_package(src, parent)` -> a writable copy of a package."""
    return _copy_package


@pytest.fixture
def edit_article():
    return _edit_article


@pytest.fixture
def edit_sidecar():
    return _edit_sidecar


@pytest.fixture
def make_package():
    """`make_package(parent, pid, body=..., ...)` -> a synthetic package."""
    return _make_package
