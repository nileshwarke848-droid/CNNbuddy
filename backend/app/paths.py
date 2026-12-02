"""Runtime file locations for source and packaged CNNbuddy builds.

The packaged Windows app writes user data outside its install folder, where
updates cannot overwrite it and standard-user accounts can save files.
"""
from __future__ import annotations

import os

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SOURCE_DATA_DIR = os.path.join(_APP_DIR, "data")
DATA_DIR = os.path.abspath(os.environ.get("CNNBUDDY_DATA_DIR") or _SOURCE_DATA_DIR)


def data_path(*parts: str) -> str:
    """Return a path under CNNbuddy's writable data folder."""
    return os.path.join(DATA_DIR, *parts)


def shared_path(*parts: str) -> str:
    """Return a read-only shared asset path, with an installer override."""
    configured = os.environ.get("CNNBUDDY_SHARED_DIR")
    root = os.path.abspath(configured) if configured else os.path.abspath(os.path.join(_APP_DIR, "..", "shared"))
    return os.path.join(root, *parts)
