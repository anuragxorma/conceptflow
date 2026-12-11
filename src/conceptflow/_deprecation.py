"""
Deprecation warnings, following the policy in docs/api-stability.md: a
deprecated name keeps working for at least one minor release and says what
replaces it and in which version it will be removed.
"""

from __future__ import annotations

import os
import sys
import warnings

# The next minor release, in which what 0.7.0 deprecates is removed.
NEXT_REMOVAL = "0.8.0"

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def warn_deprecated(old: str, new: str, removal: str, stacklevel: int = 3) -> None:
    """Warn that ``old`` is deprecated in favour of ``new`` until ``removal``."""
    warnings.warn(
        f"{old} is deprecated; use {new} instead. It will be removed in "
        f"ConceptFlow {removal}.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def warn_deprecated_usage(message: str) -> None:
    """
    Warn with ``message`` about a deprecated way of calling ConceptFlow.

    The warning points at the first caller outside ConceptFlow and
    scikit-learn, so Python shows it for the user's own line (it shows
    DeprecationWarnings only for code in ``__main__`` by default).
    """
    warnings.warn(message, DeprecationWarning, stacklevel=_outside_stacklevel())


def _outside_stacklevel() -> int:
    internal = [_PACKAGE_DIR]
    sklearn = sys.modules.get("sklearn")
    if sklearn is not None and getattr(sklearn, "__file__", None):
        internal.append(os.path.dirname(os.path.abspath(sklearn.__file__)) + os.sep)

    # Level 1 is warn_deprecated_usage itself; count up to the first frame
    # that is neither ConceptFlow, scikit-learn nor a dataclass-generated
    # __init__ (whose file is "<string>").
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and (
        frame.f_code.co_filename.startswith(tuple(internal))
        or (frame.f_code.co_filename == "<string>" and frame.f_code.co_name == "__init__")
    ):
        frame = frame.f_back
        level += 1
    return level


def check_name_list(names, kind: str) -> None:
    """
    Warn when a single string is given where a list of names is expected.

    ``kind`` says which names, e.g. "object names". A string is read as
    one name per character, which is almost never what was meant.
    """
    if isinstance(names, str):
        warn_deprecated_usage(
            f"Passing a single string as {kind} is deprecated: {names!r} is read "
            f"as {len(names)} name{'s' if len(names) != 1 else ''}, one per "
            f"character. Pass a list instead, e.g. {[names]!r} for one name or "
            f"list({names!r}) for one name per character. A single string will "
            f"raise a TypeError in ConceptFlow {NEXT_REMOVAL}."
        )
