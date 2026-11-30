"""Meltiro: agentic LLM-assisted data extraction for systematic reviews.

The names re-exported here are the stable, library-first surface a downstream
consumer imports. Import them from the package
root, `from meltiro import validate_value`, not from their defining modules:
the deep module paths are internal and may move between releases, while this
surface is what the consumer contract pins.

Grouped by what they do:

  - Validation: `validate_value` (single-field, the per-save entry point),
    `validate_extraction_output` (batch re-validation), and `ValidationResult`.
  - Config bundle: `load_config_bundle` and the frozen `ConfigBundle` it
    returns (carrying the content fingerprints a consumer pins).
  - Paper package: `load_paper` and the frozen `Paper` it returns. The
    format belongs to `alteksto`, a declared dependency: it validates a
    package and renders it, and `load_paper` reads nothing else.
  - Run statuses: the `RUN_STATUSES` vocabulary plus the `TERMINAL_STATUSES`
    and `VALIDATED_STATUSES` subsets.

The model registry is not re-exported here. It belongs to the shared
`direktoro` package, a declared dependency of this one, and a consumer that
wants it imports it from there.

Everything above is importable with direktoro absent. That is what lets a
package-reading consumer install this wheel `--no-deps` — a way of skipping the
PROVIDER LAYER (direktoro and the provider SDKs it brings), not a claim that
the package has no dependencies. `alteksto` (with its own dependencies, lxml,
Pillow and PyMuPDF) and `pyyaml` are still required by this import itself
(`meltiro.paper` and `meltiro.reference_lists`), and `python-dotenv` by the
CLI, so such a consumer installs those by hand.
`meltiro.cli` imports direktoro at module scope and is outside the promise:
the contract is about `import meltiro`, not about the command.
"""

from meltiro.config_bundle import ConfigBundle, load_config_bundle
from meltiro.paper import Paper, load_paper
from meltiro.statuses import (
    RUN_STATUSES,
    TERMINAL_STATUSES,
    VALIDATED_STATUSES,
)
from meltiro.validators import (
    ValidationResult,
    validate_extraction_output,
    validate_value,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    # Validation
    "validate_value",
    "validate_extraction_output",
    "ValidationResult",
    # Config bundle
    "load_config_bundle",
    "ConfigBundle",
    # Paper package
    "load_paper",
    "Paper",
    # Run statuses
    "RUN_STATUSES",
    "TERMINAL_STATUSES",
    "VALIDATED_STATUSES",
]
