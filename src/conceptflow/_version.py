"""The installed ConceptFlow version.

``pyproject.toml`` (``[project] version``) is the single source; this reads it
back from the installed package metadata. Importing ConceptFlow therefore
requires the package to be installed (``uv sync`` or ``pip install``).
"""

from importlib.metadata import version

__version__ = version("conceptflow")
